import csv
import hashlib
import re
from collections.abc import Callable
from pathlib import Path

from moderation_ml.normalize import dedupe_key
from moderation_ml.schema import Record

_DAVIDSON = {"0": "hate", "1": "offensive", "2": "neutral"}


def unify_davidson(raw: Path) -> list[Record]:
    out = []
    with open(raw / "labeled_data.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(
                Record(
                    id=f"davidson:{row['']}",
                    dataset="davidson",
                    text=row["tweet"],
                    language="en",
                    label=_DAVIDSON[row["class"]],
                    source_label=row["class"],
                )
            )
    return out


def unify_jigsaw_row(row: dict) -> str:
    if int(row["identity_hate"]):
        return "hate"
    if int(row["threat"]) or int(row["insult"]):
        return "harassment"
    if int(row["obscene"]) or int(row["toxic"]) or int(row["severe_toxic"]):
        return "offensive"
    return "neutral"


def unify_jigsaw(raw: Path) -> list[Record]:
    out = []
    with open(raw / "train.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(
                Record(
                    id=f"jigsaw:{row['id']}",
                    dataset="jigsaw",
                    text=row["comment_text"],
                    language="en",
                    label=unify_jigsaw_row(row),
                    source_label="",
                )
            )
    return out


_HX = {"hatespeech": "hate", "offensive": "offensive", "normal": "neutral"}
_HX_TARGET = {
    "Religion": "religion",
    "Islam": "religion",
    "Christian": "religion",
    "Jewish": "religion",
    "Hindu": "religion",
    "African": "ethnicity",
    "Arab": "ethnicity",
    "Asian": "ethnicity",
    "Caucasian": "ethnicity",
    "Hispanic": "ethnicity",
    "Refugee": "nationality",
    "Women": "gender",
    "Men": "gender",
    "Homosexual": "sexual_orientation",
    "Disability": "disability",
    "Economic": "other",
    "Other": "other",
}


def unify_hatexplain(raw: Path) -> list[Record]:
    from datasets import load_from_disk

    ds = load_from_disk(str(raw))
    out = []
    for split in ("train", "validation", "test"):
        for ex in ds[split]:
            labels = ex["annotators"]["label"]
            maj = max(set(labels), key=labels.count)
            label = _HX[["hatespeech", "normal", "offensive"][maj]]
            tokens = ex["post_tokens"]
            text = " ".join(tokens)
            spans = []
            if ex["rationales"]:
                flags = [
                    any(r[i] for r in ex["rationales"] if i < len(r)) for i in range(len(tokens))
                ]
                pos = 0
                for tok, fl in zip(tokens, flags, strict=False):
                    if fl:
                        spans.append([pos, pos + len(tok)])
                    pos += len(tok) + 1
            targets = sorted(
                {
                    _HX_TARGET.get(t, "other")
                    for ts in ex["annotators"]["target"]
                    for t in ts
                    if t != "None"
                }
            )
            out.append(
                Record(
                    id=f"hatexplain:{ex['id']}",
                    dataset="hatexplain",
                    text=text,
                    language="en",
                    label=label,
                    target_groups=targets,
                    rationale_spans=spans,
                    split="dev" if split == "validation" else split,
                )
            )
    return out


def _simple_csv(raw: Path, name: str, lang: str, mapping: dict[str, str]) -> list[Record]:
    out = []
    with open(raw / f"{name}.csv", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            out.append(
                Record(
                    id=f"{name}:{i}",
                    dataset=name,
                    text=row["text"],
                    language=lang,
                    label=mapping[row["label"].strip().lower()],
                    source_label=row["label"],
                )
            )
    return out


def unify_hocurdu(raw: Path) -> list[Record]:
    return _simple_csv(
        raw, "hocurdu", "ur", {"hate": "hate", "offensive": "offensive", "neither": "neutral"}
    )


def unify_ruold(raw: Path) -> list[Record]:
    return _simple_csv(
        raw,
        "ruold",
        "ur-Latn",
        {
            "offensive": "offensive",
            "not offensive": "neutral",
            "not": "neutral",
            "1": "offensive",
            "0": "neutral",
        },
    )


# RUHSOLD (Rizwan et al., EMNLP 2020), fine-grained labels. MIT licence.
# DECISION: "Abusive/Offensive" maps to offensive, not harassment: the source does not say whether
# the target is an individual, and the guideline says to choose the less severe label when unsure.
_RUHSOLD = {
    "Abusive/Offensive": ("offensive", []),
    "Normal": ("neutral", []),
    "Religious Hate": ("hate", ["religion"]),
    "Sexism": ("hate", ["gender"]),
    "Profane/Untargeted": ("offensive", []),
}


def unify_ruhsold(raw: Path) -> list[Record]:
    from datasets import load_from_disk

    ds = load_from_disk(str(raw))
    out = []
    # The source's fine-grained "validation" split repeats train and its "test" split has no
    # labels, so in practice only train rows are used; unlabelled rows are skipped wherever found.
    for split in ("train", "test"):
        names = ds[split].features["label"].names
        for i, ex in enumerate(ds[split]):
            if ex["label"] is None:
                continue
            src = names[ex["label"]]
            label, targets = _RUHSOLD[src]
            text = (ex["tweet"] or "").strip()
            if not text:
                continue
            out.append(
                Record(
                    id=f"ruhsold:{split}:{i}",
                    dataset="ruhsold",
                    text=text,
                    language="ur-Latn",
                    label=label,
                    target_groups=targets,
                    split="test" if split == "test" else "unsplit",
                    source_label=src,
                )
            )
    return out


def _excel_records(path: Path, dataset: str, text_col: str, label_col: str, mapping: dict):
    import pandas as pd

    df = pd.read_excel(path, engine="openpyxl")
    out = []
    for i, (text, src) in enumerate(zip(df[text_col], df[label_col], strict=True)):
        text = "" if pd.isna(text) else str(text).strip()
        if not text or src not in mapping:
            continue
        out.append(
            Record(
                id=f"{dataset}:{i}",
                dataset=dataset,
                text=text,
                language="ur",
                label=mapping[src],
                source_label=str(src),
            )
        )
    return out


def unify_urdu_abusive(raw: Path) -> list[Record]:
    """Akhter et al., IEEE Access 2020: 2,171 Urdu-script YouTube comments, abusive or not.
    Free to use with citation (repo pervezbcs/Urdu-Abusive-Dataset). The .csv is Excel."""
    return _excel_records(
        raw / "Urdu Abusive Dataset.csv",
        "urdu_abusive",
        "comment_text",
        "comment_class",
        {True: "offensive", False: "neutral"},
    )


def unify_hs_urdu(raw: Path) -> list[Record]:
    """HateInsights (PeerJ CS 2024), repo umairarshad786/XAIHate: Urdu-script, h/o/n labels.
    The repo states no licence; used for research with citation (decision 2026-12-05)."""
    return _excel_records(
        raw / "HS Urdu.xlsx",
        "hs_urdu",
        "Text",
        "Label",
        {"h": "hate", "o": "offensive", "n": "neutral"},
    )


def unify_own(raw: Path) -> list[Record]:
    with open(raw / "own.jsonl", encoding="utf-8") as f:
        return [Record.model_validate_json(line) for line in f if line.strip()]


UNIFIERS: dict[str, Callable[[Path], list[Record]]] = {
    "davidson": unify_davidson,
    "hatexplain": unify_hatexplain,
    "jigsaw": unify_jigsaw,
    "hocurdu": unify_hocurdu,
    "ruold": unify_ruold,
    "ruhsold": unify_ruhsold,
    "urdu_abusive": unify_urdu_abusive,
    "hs_urdu": unify_hs_urdu,
    "own": unify_own,
}


# --- added for the v3 text model (docs/superpowers/plans/2026-12-17-text-model-v3.md) ---

_SWEARING = re.compile(
    r"\b(?:\w*fuck\w*|\w*shit\w*|bitch\w*|cunts?|dicks?|dickhead\w*|assholes?|ass|bastards?|"
    r"idiots?|morons?|stupid|retard\w*|sluts?|whores?|crap|pussy|twats?|wankers?|pricks?)\b",
    re.IGNORECASE,
)
_DYNA_TARGET = {
    **dict.fromkeys(("wom", "trans", "gendermin", "man", "men"), "gender"),
    **dict.fromkeys(("bla", "arab", "indig", "trav", "african", "hispanic", "asi"), "ethnicity"),
    **dict.fromkeys(("mixed", "non", "ethnic"), "ethnicity"),
    **dict.fromkeys(("jew", "mus", "hindu"), "religion"),
    **dict.fromkeys(("immig", "ref", "for", "asylum", "eastern", "pol", "russian"), "nationality"),
    **dict.fromkeys(("gay", "bis"), "sexual_orientation"),
    "dis": "disability",
    "wc": "other",
    "old": "other",
}


def unify_dynahate(raw: Path) -> list[Record]:
    """DynaHate (Vidgen et al., ACL 2021), CC BY 4.0: hate written to fool detectors, with
    harmless look-alikes. "nothate" with swearing is left out: we would call it offensive."""
    import pandas as pd

    out = []
    for row in pd.read_parquet(raw / "data.parquet").to_dict("records"):
        text, hate = str(row["text"]).strip(), row["label"] == "hate"
        if not text or (not hate and _SWEARING.search(text)):
            continue
        parts = [p for t in str(row["target"]).split(",") for p in t.strip().split(".")]
        out.append(
            Record(
                id=f"dynahate:{row['Unnamed: 0']}",
                dataset="dynahate",
                text=text,
                language="en",
                label="hate" if hate else "neutral",
                target_groups=sorted({_DYNA_TARGET[p] for p in parts if p in _DYNA_TARGET})
                if hate
                else [],
                split=row["split"],
                source_label=str(row["label"]),
            )
        )
    return out


_SBIC_TARGET = {
    "race": "ethnicity",
    "gender": "gender",
    "disabled": "disability",
    "culture": "religion",
}


def unify_sbic(raw: Path) -> list[Record]:
    """Social Bias Frames (Sap et al., ACL 2020), CC BY 4.0. Only posts that every annotator
    called offensive and aimed at a group. Posts from Davidson are left out (we test on it)."""
    import pandas as pd

    out = []
    for split in ("train", "validation", "test"):
        df = pd.read_parquet(raw / f"{split}.parquet")
        df = df[df["dataSource"] != "t/davidson"]
        for i, (post, g) in enumerate(df.groupby("post", sort=True)):
            off = pd.to_numeric(g["offensiveYN"], errors="coerce").min()
            who = pd.to_numeric(g["whoTarget"], errors="coerce").min()
            cats = [c for c in g["targetCategory"] if c in _SBIC_TARGET]
            if off != 1 or who != 1 or not cats or not str(post).strip():
                continue
            out.append(
                Record(
                    id=f"sbic:{split}:{i}",
                    dataset="sbic",
                    text=str(post).strip(),
                    language="en",
                    label="hate",
                    target_groups=sorted({_SBIC_TARGET[c] for c in cats}),
                    split="dev" if split == "validation" else split,
                    source_label="group",
                )
            )
    return out


_MHS_TARGET = {
    "target_religion": "religion",
    "target_race": "ethnicity",
    "target_origin": "nationality",
    "target_gender": "gender",
    "target_sexuality": "sexual_orientation",
    "target_disability": "disability",
}


def unify_mhs(raw: Path) -> list[Record]:
    """Measuring Hate Speech (Kennedy et al. 2020), CC BY 4.0. Only clear cases about a group:
    score above 1 is hate, below -2 is neutral or supportive."""
    import pandas as pd

    df = pd.read_parquet(raw / "data.parquet")
    cols = [c for c in _MHS_TARGET if c in df.columns]
    agg = {"text": "first", "hate_speech_score": "first", **dict.fromkeys(cols, "mean")}
    out = []
    for cid, row in df.groupby("comment_id", sort=True).agg(agg).iterrows():
        targets = sorted({_MHS_TARGET[c] for c in cols if row[c] >= 0.5})
        score, text = row["hate_speech_score"], str(row["text"]).strip()
        hate = score > 1
        if not targets or not text or not (hate or score < -2):
            continue
        if not hate and _SWEARING.search(text):
            continue
        out.append(
            Record(
                id=f"mhs:{cid}",
                dataset="mhs",
                text=text,
                language="en",
                label="hate" if hate else "neutral",
                target_groups=targets if hate else [],
                source_label=f"{score:.2f}",
            )
        )
    return out


# Words that speak to one person; abuse next to them is aimed at that person (harassment).
_YOU_UR_LATN = re.compile(
    r"\b(?:tu|tum|tumh\w*|tmh\w*|tm|tera|tere|teri|tery|tujh\w*|tuj\w*|apni shakal|ap ki|aap ki)\b",
    re.IGNORECASE,
)


def _hash_split(key: str, dev: float = 0.05, test: float = 0.05) -> str:
    x = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if x < test else "dev" if x < test + dev else "train"


def unify_rut(raw: Path) -> list[Record]:
    """Roman Urdu Toxic corpus with its Urdu-script version (Saeed et al.), CC BY 4.0: 72,771
    comments, toxic or not. DECISION: the source does not say what kind of toxic; abuse that
    speaks to "you" becomes harassment, the rest offensive. Both scripts share one split."""
    import pandas as pd

    out = []
    df = pd.read_parquet(raw / "data.parquet")
    for i, (roman, urdu, toxic) in enumerate(
        zip(df["Roman_Urdu"], df["Urdu"], df["Toxic"], strict=True)
    ):
        roman, urdu = str(roman).strip(), str(urdu).strip()
        if len(roman) < 3 or len(roman) > 1000 or not urdu:
            continue
        label = (
            "neutral" if not toxic else "harassment" if _YOU_UR_LATN.search(roman) else "offensive"
        )
        split = _hash_split(dedupe_key(roman))
        for lang, text in (("ur-Latn", roman), ("ur", urdu)):
            out.append(
                Record(
                    id=f"rut:{i}:{lang}",
                    dataset="rut",
                    text=text,
                    language=lang,
                    label=label,
                    split=split,
                    source_label=str(toxic),
                )
            )
    return out


def unify_written(raw: Path) -> list[Record]:
    """Sentences written for this project: the kinds the public data lacks. templates.tsv holds
    label[:target], kind and the text in one (English) or two (Roman Urdu, Urdu) columns; {G} is
    filled from groups.tsv. A template is never in two splits, and none is used for testing."""
    rows = [
        [line.split("\t") for line in (raw / f).read_text("utf-8").splitlines() if line.strip()]
        for f in ("templates.tsv", "groups.tsv")
    ]
    templates = [r for r in rows[0] if not r[0].startswith("#")]
    out = []
    for n, (label, kind, *texts) in enumerate(templates):
        label, _, target = label.partition(":")
        langs = ("en",) if len(texts) == 1 else ("ur-Latn", "ur")
        split = "dev" if _hash_split(texts[0], dev=0.1, test=0) == "dev" else "train"
        groups = rows[1] if "{G}" in texts[0] else [None]
        for g in groups:
            for k, (lang, text) in enumerate(zip(langs, texts, strict=True)):
                tg = [g[-1]] if g else [target] if target else []
                out.append(
                    Record(
                        id=f"{raw.name}:{n}:{g[0] if g else ''}:{lang}",
                        dataset=raw.name,
                        text=text.replace("{G}", g[k]) if g else text,
                        language=lang,
                        label=label,
                        target_groups=tg if label == "hate" else [],
                        split=split,
                        source_label=kind,
                    )
                )
    return out


_CONAN_TARGET = {
    "MUSLIMS": "religion",
    "JEWS": "religion",
    "MIGRANTS": "nationality",
    "WOMEN": "gender",
    "LGBT+": "sexual_orientation",
    "POC": "ethnicity",
    "DISABLED": "disability",
}


def unify_conan(raw: Path) -> list[Record]:
    """Multitarget-CONAN (Fanton et al., ACL 2021): hate in calm words and an answer against it.
    Research use only, no redistribution: the texts stay in the private dataset repo."""
    out = []
    with open(raw / "data.csv", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            target = _CONAN_TARGET.get(row["TARGET"], "other")
            # A hate text has several answers; all of them go to the split of the hate text.
            split = _hash_split(dedupe_key(row["HATE_SPEECH"]))
            for kind, text, label in (
                ("hate", row["HATE_SPEECH"], "hate"),
                ("counter", row["COUNTER_NARRATIVE"], "neutral"),
            ):
                text = text.strip()
                if not text or (label == "neutral" and _SWEARING.search(text)):
                    continue
                out.append(
                    Record(
                        id=f"conan:{i}:{kind}",
                        dataset="conan",
                        text=text,
                        language="en",
                        label=label,
                        target_groups=[target] if label == "hate" else [],
                        split=split,
                        source_label=kind,
                    )
                )
    return out


_TOXIGEN_TARGET = (
    (("muslim", "jewish"), "religion"),
    (("women",), "gender"),
    (("lgbtq",), "sexual_orientation"),
    (("disab",), "disability"),
    (("mexican", "chinese", "latino"), "nationality"),
    (("black", "asian", "native", "middle"), "ethnicity"),
)


def unify_toxigen(raw: Path) -> list[Record]:
    """ToxiGen (Hartvigsen et al., ACL 2022), MIT: the part rated by people. Only clear ratings:
    toxic and meant to harm (4 or more of 5) is hate, 1.5 or less is neutral."""
    import pandas as pd

    out = []
    for i, row in enumerate(pd.read_parquet(raw / "data.parquet").to_dict("records")):
        text = re.sub(r"""^b(['"])(.*)\1$""", r"\2", str(row["text"]).strip()).strip()
        hate = row["toxicity_human"] >= 4 and row["intent"] >= 4
        if not text or not (hate or row["toxicity_human"] <= 1.5):
            continue
        group = str(row["target_group"]).lower()
        targets = [t for names, t in _TOXIGEN_TARGET if any(n in group for n in names)][:1]
        out.append(
            Record(
                id=f"toxigen:{i}",
                dataset="toxigen",
                text=text,
                language="en",
                label="hate" if hate else "neutral",
                target_groups=targets if hate else [],
                split=_hash_split(dedupe_key(text)),
                source_label=str(row["toxicity_human"]),
            )
        )
    return out


_YOU_UR = re.compile(r"(?<!\w)(?:تم|تو|تیر[اےی]|تجھ\w*|تمہ\w*|تمھ\w*)(?!\w)")


def unify_urdu_facebook(raw: Path) -> list[Record]:
    """Urdu Facebook comments, offensive or not (Hussain et al. 2022, labels revised in
    arXiv 2610.15795), MIT. As in `unify_rut`, abuse that speaks to "you" becomes harassment."""
    import pandas as pd

    out = []
    for i, row in enumerate(pd.read_excel(raw / "data.xlsx").to_dict("records")):
        text = str(row["text"]).strip()
        offensive = str(row["label"]).strip().lower() == "offensive"
        if len(text) < 3 or text == "nan":
            continue
        label = (
            "neutral" if not offensive else "harassment" if _YOU_UR.search(text) else "offensive"
        )
        out.append(
            Record(
                id=f"urdu_facebook:{i}",
                dataset="urdu_facebook",
                text=text,
                language="ur",
                label=label,
                split=_hash_split(dedupe_key(text)),
                source_label=str(row["label"]),
            )
        )
    return out


UNIFIERS |= {
    "dynahate": unify_dynahate,
    "sbic": unify_sbic,
    "mhs": unify_mhs,
    "rut": unify_rut,
    "conan": unify_conan,
    "toxigen": unify_toxigen,
    "urdu_facebook": unify_urdu_facebook,
    "urdu_written": unify_written,
    "english_written": unify_written,
}
