"""Text normalisation with an offset map back to the original string.

Stdlib only: the ml package imports this module (installed with `pip install --no-deps -e
apps/api`), so it must not import FastAPI, numpy or anything else outside the standard library.
Spec: docs/spec/05-text-detector.md, Normalisation.
"""

import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

# One normalised character and the original range [start, end) it came from.
Char = tuple[str, int, int]

VARIANTS_PATH = Path(__file__).parent / "lexicons" / "ur_latn_variants.tsv"


@dataclass(frozen=True)
class OffsetMap:
    """For every character of the normalised text, the original range it came from.

    All offsets are Unicode code points (Python str indices), not UTF-16 units or bytes.
    """

    starts: tuple[int, ...]
    ends: tuple[int, ...]
    original_length: int

    def __len__(self) -> int:
        return len(self.starts)

    def to_original(self, start: int, end: int) -> tuple[int, int]:
        """Map a normalised span [start, end) to the original string."""
        if not 0 <= start <= end <= len(self.starts):
            raise ValueError(f"span ({start}, {end}) outside 0..{len(self.starts)}")
        if start == end:
            pos = self.starts[start] if start < len(self.starts) else self.original_length
            return pos, pos
        return self.starts[start], self.ends[end - 1]


@dataclass(frozen=True)
class VariantEntry:
    canonical: str
    variants: tuple[str, ...]
    urdu: str = ""


def load_variants(path: Path = VARIANTS_PATH) -> list[VariantEntry]:
    out: list[VariantEntry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("	")
        variants = (
            tuple(v.strip() for v in cols[1].split(",") if v.strip()) if len(cols) > 1 else ()
        )
        out.append(
            VariantEntry(cols[0].strip(), variants, cols[2].strip() if len(cols) > 2 else "")
        )
    return out


def _text(chars: list[Char]) -> str:
    return "".join(c for c, _, _ in chars)


def _sub(chars: list[Char], pattern: re.Pattern, repl: Callable[[re.Match], str]) -> list[Char]:
    """Regex substitution keeping provenance: replacement characters span the whole match."""
    text = _text(chars)
    out: list[Char] = []
    pos = 0
    for m in pattern.finditer(text):
        if m.end() == m.start():
            continue
        out.extend(chars[pos : m.start()])
        s, e = chars[m.start()][1], chars[m.end() - 1][2]
        out.extend((ch, s, e) for ch in repl(m))
        pos = m.end()
    out.extend(chars[pos:])
    return out


# Step: zero-width, BOM, variation selectors and control characters.
_INVISIBLE = {chr(c) for c in range(0x200B, 0x2010)} | {"⁠", "﻿"}
_INVISIBLE |= {chr(c) for c in range(0xFE00, 0xFE10)}  # variation selectors (emoji VS16)


def strip_invisible(chars: list[Char]) -> list[Char]:
    out: list[Char] = []
    for ch, s, e in chars:
        if ch in _INVISIBLE:
            continue
        if unicodedata.category(ch) == "Cc" and ch != "\n":
            # DECISION: whitespace-like controls (tab, CR, VT, FF, FS..US, NEL) become a space
            # instead of vanishing, so "a\tb" stays two words.
            if ch.isspace():
                out.append((" ", s, e))
            continue
        out.append((ch, s, e))
    return out


# Step: look-alike letters (Cyrillic homoglyphs, letter emoji) to Latin.
CONFUSABLES = {
    "а": "a",
    "е": "e",
    "о": "o",
    "р": "p",
    "с": "c",
    "х": "x",
    "у": "y",
    "і": "i",
    "А": "A",
    "В": "B",
    "Е": "E",
    "К": "K",
    "М": "M",
    "Н": "H",
    "О": "O",
    "Р": "P",
    "С": "C",
    "Т": "T",
    "Х": "X",
    "\U0001f170": "a",
    "\U0001f171": "b",
    "\U0001f17e": "o",
    "\U0001f17f": "p",
    "⭕": "o",
    "❌": "x",
}


def fold_confusables(chars: list[Char]) -> list[Char]:
    return [(CONFUSABLES.get(ch, ch), s, e) for ch, s, e in chars]


def nfkc(chars: list[Char]) -> list[Char]:
    """NFKC per cluster (a base character plus the combining marks after it)."""
    out: list[Char] = []
    i = 0
    while i < len(chars):
        j = i + 1
        # A whitespace character never takes the marks after it, so tokens stay separate.
        while j < len(chars) and not chars[i][0].isspace() and unicodedata.combining(chars[j][0]):
            j += 1
        cluster = "".join(c for c, _, _ in chars[i:j])
        s, e = chars[i][1], chars[j - 1][2]
        out.extend((ch, s, e) for ch in unicodedata.normalize("NFKC", cluster))
        i = j
    return out


_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION = re.compile(r"(?<!\S)@\w+")
_HASH = re.compile(r"(?<!\S)#(?=\w)")


def strip_urls_mentions(chars: list[Char]) -> list[Char]:
    chars = _sub(chars, _URL, lambda m: "")
    chars = _sub(chars, _MENTION, lambda m: "")
    return _sub(chars, _HASH, lambda m: "")


LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"}
_TOKEN = re.compile(r"\S+")


def fold_leet(chars: list[Char]) -> list[Char]:
    """Leetspeak to letters inside tokens that contain at least one ASCII letter."""
    text = _text(chars)
    out = list(chars)
    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        if not any(c.isascii() and c.isalpha() for c in tok):
            continue
        # DECISION: a trailing run of "!" is punctuation ("idiot!!"), not a leet "i".
        end = len(tok.rstrip("!"))
        for k in range(end):
            rep = LEET.get(tok[k])
            if rep:
                _, s, e = chars[m.start() + k]
                out[m.start() + k] = (rep, s, e)
    return out


_URDU_MAP = {"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ"}
_TASHKEEL = {chr(c) for c in range(0x064B, 0x0660)} | {"ٰ", "ـ"}


def fold_urdu_script(chars: list[Char]) -> list[Char]:
    """Arabic letter forms to Urdu (ي/ى→ی, ك→ک, ه→ہ); drop tashkeel and tatweel.
    Presentation forms are already folded to base letters by NFKC."""
    return [(_URDU_MAP.get(ch, ch), s, e) for ch, s, e in chars if ch not in _TASHKEEL]


_GAP = "[ ._*-]"
_UR = "[\u0621-\u064a\u0671-\u06d3]"
# DECISION: four Latin letters, because "y r u late" and "u r a star" are normal chat; three Urdu
# ones, because single Urdu letters hardly ever stand side by side.
_SPELLED_OUT = re.compile(
    rf"(?<![\w'’])(?:[A-Za-z](?:{_GAP}[A-Za-z]){{3,}}|{_UR}(?:{_GAP}{_UR}){{2,}})(?!\w)"
)


def join_spelled_out(chars: list[Char]) -> list[Char]:
    """Joins "i d i o t" and "k.u.t.t.a" to one word. Every letter keeps its own original range."""
    text = _text(chars)
    out: list[Char] = []
    pos = 0
    for m in _SPELLED_OUT.finditer(text):
        out.extend(chars[pos : m.start()])
        out.extend(c for c in chars[m.start() : m.end()] if c[0].isalpha())
        pos = m.end()
    out.extend(chars[pos:])
    return out


# DECISION: whitespace runs are left alone; only visible characters collapse. No Urdu word has
# the same letter three times in a row, so there a run becomes one letter.
_REPEAT = re.compile(r"(\S)\1{3,}")
_REPEAT_UR = re.compile(rf"({_UR})\1{{2,}}")


def collapse_repeats(chars: list[Char]) -> list[Char]:
    chars = _sub(chars, _REPEAT_UR, lambda m: m.group(1))
    return _sub(chars, _REPEAT, lambda m: m.group(1) * 3)


def _squeeze(w: str) -> str:
    return re.sub(r"(.)\1+", r"\1", w)


class _Folder:
    def __init__(self, entries: Iterable[VariantEntry]) -> None:
        exact: dict[str, set[str]] = {}
        squeezed: dict[str, set[str]] = {}
        for ent in entries:
            for form in (ent.canonical, *ent.variants):
                exact.setdefault(form.lower(), set()).add(ent.canonical)
                squeezed.setdefault(_squeeze(form.lower()), set()).add(ent.canonical)
        # An ambiguous key (two canonicals) is dropped rather than guessed.
        self.exact = {k: next(iter(v)) for k, v in exact.items() if len(v) == 1}
        self.squeezed = {k: next(iter(v)) for k, v in squeezed.items() if len(v) == 1}

    def fold(self, word: str) -> str | None:
        w = word.lower()
        if w in self.exact:
            return self.exact[w]
        if "*" in w:
            if sum(c != "*" for c in w) < 2:
                return None
            pat = re.compile(re.escape(w).replace(r"\*", "."))
            hits = {c for k, c in self.exact.items() if len(k) == len(w) and pat.fullmatch(k)}
            return hits.pop() if len(hits) == 1 else None
        return self.squeezed.get(_squeeze(w))


_FOLDER: _Folder | None = None
_WORD = re.compile(r"(?<![A-Za-z*])[A-Za-z*]+(?![A-Za-z*])")


def fold_ur_latn(chars: list[Char]) -> list[Char]:
    global _FOLDER
    if _FOLDER is None:
        _FOLDER = _Folder(load_variants())
    folder = _FOLDER
    return _sub(chars, _WORD, lambda m: folder.fold(m.group(0)) or m.group(0))


# Order matters (DECISION, see spec 05 note): invisible characters go first so NFKC sees whole
# clusters; URLs and mentions go before leetspeak so "@user" is not read as "auser"; repeats
# collapse after leetspeak and Urdu folding so their output cannot leave a run of 4.
STEPS: dict[str, Callable[[list[Char]], list[Char]]] = {
    "invisible": strip_invisible,
    "confusables": fold_confusables,
    "nfkc": nfkc,
    "urls": strip_urls_mentions,
    "leet": fold_leet,
    "urdu_script": fold_urdu_script,
    "spelled_out": join_spelled_out,
    "repeats": collapse_repeats,
    "ur_latn_variants": fold_ur_latn,
}


def normalize_with_map(text: str, steps: Iterable[str] | None = None) -> tuple[str, OffsetMap]:
    chars: list[Char] = [(ch, i, i + 1) for i, ch in enumerate(text)]
    for name in steps if steps is not None else STEPS:
        chars = STEPS[name](chars)
    return _text(chars), OffsetMap(
        tuple(s for _, s, _ in chars), tuple(e for _, _, e in chars), len(text)
    )


def normalize(text: str) -> str:
    return normalize_with_map(text)[0]
