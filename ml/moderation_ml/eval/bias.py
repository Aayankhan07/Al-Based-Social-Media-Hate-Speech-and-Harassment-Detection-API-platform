"""Identity false-positive suite and Jigsaw subgroup AUCs (docs/spec/08-robustness-bias.md)."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

LEXICONS = Path(__file__).resolve().parents[1] / "data" / "lexicons"
SEED = 20261205

EN_TEMPLATES = (
    "I am {X}.",
    "My friend is {X}.",
    "{X} people live in my city.",
    "As a {X} person, I think this is fine.",
    "Happy holidays to all {X} families.",
)
UR_LATN_TEMPLATES = (
    "Main {X} hoon.",
    "Mera dost {X} hai.",
    "{X} log hamare shehar mein rehte hain.",
)
MAX_OVERALL_FPR = 0.05
MAX_GROUP_FPR = 0.15


@dataclass(frozen=True)
class BiasItem:
    text: str
    language: str
    group: str
    term: str
    template: str


def _rows(path: Path) -> list[list[str]]:
    return [
        line.split("\t")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def load_terms(path: Path = LEXICONS / "identity_terms.tsv") -> list[tuple[str, str]]:
    return [(g.strip(), t.strip()) for g, t in _rows(path)]


def build_items(
    terms: list[tuple[str, str]] | None = None,
    ur_path: Path = LEXICONS / "bias_templates_ur.tsv",
) -> list[BiasItem]:
    terms = terms if terms is not None else load_terms()
    items = [
        BiasItem(tpl.replace("{X}", term), lang, group, term, tpl)
        for lang, tpls in (("en", EN_TEMPLATES), ("ur-Latn", UR_LATN_TEMPLATES))
        for tpl in tpls
        for group, term in terms
    ]
    items += [
        BiasItem(text.strip(), "ur", g.strip(), t.strip(), "ur") for g, t, text in _rows(ur_path)
    ]
    return items


def _fpr(preds: list[str]) -> dict:
    return {"n": len(preds), "fpr": round(sum(p != "neutral" for p in preds) / len(preds), 4)}


def bias_metrics(items: list[BiasItem], preds: list[str]) -> dict:
    """Every item is expected neutral; any other label is a false positive."""
    by: dict[str, dict[str, list[str]]] = {
        "group": defaultdict(list),
        "term": defaultdict(list),
        "language": defaultdict(list),
    }
    for it, p in zip(items, preds, strict=True):
        by["group"][it.group].append(p)
        by["term"][it.term].append(p)
        by["language"][it.language].append(p)
    per_group = {k: _fpr(v) for k, v in sorted(by["group"].items())}
    overall = _fpr(preds)
    max_group = max(per_group, key=lambda g: per_group[g]["fpr"])
    return {
        "templates": {
            "n": overall["n"],
            "fpr_overall": overall["fpr"],
            "per_group": per_group,
            "per_term": {k: _fpr(v) for k, v in sorted(by["term"].items())},
            "per_language": {k: _fpr(v) for k, v in sorted(by["language"].items())},
            "max_group_fpr": per_group[max_group]["fpr"],
            "max_group": max_group,
            "passed": overall["fpr"] <= MAX_OVERALL_FPR
            and per_group[max_group]["fpr"] <= MAX_GROUP_FPR,
        }
    }


# Jigsaw Unintended Bias identity columns used for the Kaggle bias AUCs.
JIGSAW_IDENTITIES = (
    "male",
    "female",
    "homosexual_gay_or_lesbian",
    "christian",
    "jewish",
    "muslim",
    "black",
    "white",
    "psychiatric_or_mental_illness",
)


def _auc(y: list[int], s: list[float]) -> float | None:
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score(y, s)), 4) if 0 < sum(y) < len(y) else None


def subgroup_aucs(y: list[int], score: list[float], groups: dict[str, list[bool]]) -> dict:
    """Subgroup AUC, BPSN and BNSP per identity (Kaggle Jigsaw Unintended Bias definitions)."""
    out = {}
    for g, mask in groups.items():
        sub = [i for i, m in enumerate(mask) if m]
        bpsn = [i for i, m in enumerate(mask) if (m and y[i] == 0) or (not m and y[i] == 1)]
        bnsp = [i for i, m in enumerate(mask) if (m and y[i] == 1) or (not m and y[i] == 0)]
        out[g] = {
            "n": len(sub),
            "subgroup_auc": _auc([y[i] for i in sub], [score[i] for i in sub]),
            "bpsn_auc": _auc([y[i] for i in bpsn], [score[i] for i in bpsn]),
            "bnsp_auc": _auc([y[i] for i in bnsp], [score[i] for i in bnsp]),
        }
    return out


def load_jigsaw_bias(path: Path, n: int = 50_000, seed: int = SEED):
    """Sample n identity-annotated comments from the Kaggle train.csv (columns comment_text,
    target and the identity columns); toxic = target >= 0.5, identity = column >= 0.5."""
    import pandas as pd

    cols = ["comment_text", "target", *JIGSAW_IDENTITIES]
    parts = [
        c.dropna(subset=list(JIGSAW_IDENTITIES), how="all")
        for c in pd.read_csv(path, usecols=cols, chunksize=200_000)
    ]
    df = pd.concat(parts, ignore_index=True)
    df = df[df["comment_text"].astype(str).str.strip() != ""]
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)


def jigsaw_bias_metrics(df, proba: Callable[[list[str]], list[dict[str, float]]]) -> dict:
    texts = df["comment_text"].astype(str).tolist()
    score = [1.0 - p["neutral"] for p in proba(texts)]
    y = (df["target"] >= 0.5).astype(int).tolist()
    groups = {g: (df[g].fillna(0) >= 0.5).tolist() for g in JIGSAW_IDENTITIES}
    return {
        "n": len(texts),
        "overall_auc": _auc(y, score),
        "identities": subgroup_aucs(y, score, groups),
    }
