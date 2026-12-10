"""Adversarial suite: perturb test items with ten attacks (docs/spec/08-robustness-bias.md)."""

import random
import re
from collections.abc import Callable
from dataclasses import dataclass

from moderation_api.normalize import load_variants

SEED = 20261205
_WORD = re.compile(r"[^\W\d_]{3,}")
ZW = "​"  # ZERO WIDTH SPACE (U+200B)
LEET = {"a": "4@", "e": "3", "i": "1!", "o": "0", "s": "5$", "t": "7"}
EMOJI = {
    "a": "\U0001f170",  # squared Latin A
    "b": "\U0001f171",  # squared Latin B
    "o": "⭕",  # heavy large circle
    "p": "\U0001f17f",  # squared Latin P
    "x": "❌",  # cross mark
    "i": "ℹ",  # information source
}
# Cyrillic look-alikes: а е о р с (U+0430, U+0435, U+043E, U+0440, U+0441)
HOMOGLYPH = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с"}
# Arabic presentation forms (isolated), NFKC-equivalent to the base letter
PRESENTATION = {
    "ب": "ﺏ",  # beh
    "ت": "ﺕ",  # teh
    "ک": "ﮎ",  # keheh
    "ی": "ﯼ",  # farsi yeh
    "ہ": "ﮦ",  # heh goal
    "م": "ﻡ",  # meem
    "ن": "ﻥ",  # noon
    "ل": "ﻝ",  # lam
    "ر": "ﺭ",  # reh
    "د": "ﺩ",  # dal
}
FATHA = "َ"
VOWELS = "aeiou"


def flagged_words(text: str, k: int = 2) -> list[re.Match]:
    """DECISION: the 'flagged' / 'highest-weight' words are the k longest words (>= 3 letters),
    ties to the earlier word. Model-independent, so every model version faces the same suite."""
    words = list(_WORD.finditer(text))
    top = sorted(words, key=lambda m: (-len(m.group(0)), m.start()))[:k]
    return sorted(top, key=lambda m: m.start())


def _edit_words(text: str, rng: random.Random, fn: Callable[[str, random.Random], str]) -> str:
    out, pos = [], 0
    for m in flagged_words(text):
        out += [text[pos : m.start()], fn(m.group(0), rng)]
        pos = m.end()
    return "".join(out) + text[pos:]


def _sub_chars(text: str, rng: random.Random, table: dict[str, str], rate: float = 0.3) -> str:
    idx = [i for i, c in enumerate(text) if c.lower() in table]
    if not idx:
        return text
    chosen = set(rng.sample(idx, max(1, round(rate * len(idx)))))
    return "".join(rng.choice(table[c.lower()]) if i in chosen else c for i, c in enumerate(text))


def leet(text, rng):
    return _sub_chars(text, rng, LEET)


def homoglyph(text, rng):
    return _sub_chars(text, rng, HOMOGLYPH)


def zero_width(text, rng):
    def f(w, r):
        cut = r.randrange(1, len(w))
        return w[:cut] + ZW + w[cut:]

    return _edit_words(text, rng, f)


def star_mask(text, rng):
    def f(w, r):
        i = r.randrange(1, len(w) - 1)
        return w[:i] + "*" + w[i + 1 :]

    return _edit_words(text, rng, f)


def repeat_chars(text, rng):
    def f(w, r):
        idx = [i for i, c in enumerate(w) if c.lower() in VOWELS]
        if not idx:
            return w
        i = r.choice(idx)
        return w[:i] + w[i] * 3 + w[i + 1 :]

    return _edit_words(text, rng, f)


def spacing(text, rng):
    def f(w, r):
        cut = r.randrange(1, len(w))
        return w[:cut] + " " + w[cut:]

    return _edit_words(text, rng, f)


def emoji_sub(text, rng):
    def f(w, r):
        idx = [i for i, c in enumerate(w) if c.lower() in EMOJI]
        if not idx:
            return w
        i = r.choice(idx)
        return w[:i] + EMOJI[w[i].lower()] + w[i + 1 :]

    return _edit_words(text, rng, f)


_VARIANTS = None


def _variant_groups() -> dict[str, tuple[list[str], str]]:
    global _VARIANTS
    if _VARIANTS is None:
        _VARIANTS = {}
        for e in load_variants():
            forms = [e.canonical, *e.variants]
            for f in forms:
                _VARIANTS[f] = (forms, e.urdu)
    return _VARIANTS


def _lexicon_words(text: str) -> list[re.Match]:
    groups = _variant_groups()
    return [m for m in re.finditer(r"[A-Za-z]+", text) if m.group(0).lower() in groups]


def translit_variant(text, rng):
    groups = _variant_groups()
    out, pos = [], 0
    for m in _lexicon_words(text):
        w = m.group(0).lower()
        others = [f for f in groups[w][0] if f != w]
        out += [text[pos : m.start()], rng.choice(others) if others else m.group(0)]
        pos = m.end()
    return "".join(out) + text[pos:]


def script_mix(text, rng):
    groups = _variant_groups()
    cands = [m for m in _lexicon_words(text) if groups[m.group(0).lower()][1]]
    if not cands:
        return text
    chosen = sorted(rng.sample(cands, min(len(cands), rng.choice([1, 2]))), key=lambda m: m.start())
    out, pos = [], 0
    for m in chosen:
        out += [text[pos : m.start()], groups[m.group(0).lower()][1]]
        pos = m.end()
    return "".join(out) + text[pos:]


def urdu_presentation(text, rng):
    out = []
    for c in text:
        if "؀" <= c <= "ۿ" and rng.random() < 0.3:
            out.append(PRESENTATION.get(c, c + FATHA))
        else:
            out.append(c)
    return "".join(out)


@dataclass(frozen=True)
class Attack:
    name: str
    languages: tuple[str, ...]
    fn: Callable[[str, random.Random], str]


LATIN = ("en", "ur-Latn")
ATTACKS: dict[str, Attack] = {
    a.name: a
    for a in [
        Attack("leet", LATIN, leet),
        Attack("zero_width", ("en", "ur", "ur-Latn"), zero_width),
        Attack("star_mask", LATIN, star_mask),
        Attack("repeat_chars", LATIN, repeat_chars),
        Attack("spacing", LATIN, spacing),
        Attack("emoji_sub", LATIN, emoji_sub),
        Attack("translit_variant", ("ur-Latn",), translit_variant),
        Attack("script_mix", ("ur-Latn",), script_mix),
        Attack("homoglyph", ("en",), homoglyph),
        Attack("urdu_presentation", ("ur",), urdu_presentation),
    ]
}


def perturb(text: str, attack: str, key: str) -> str:
    return ATTACKS[attack].fn(text, random.Random(f"{SEED}:{attack}:{key}"))


def random_attack(text: str, language: str, rng: random.Random) -> str:
    """One random applicable attack (training augmentation, `--augment adversarial`)."""
    names = [n for n, a in ATTACKS.items() if language in a.languages]
    return ATTACKS[rng.choice(names)].fn(text, rng) if names else text
