import csv
from collections.abc import Callable
from pathlib import Path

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
