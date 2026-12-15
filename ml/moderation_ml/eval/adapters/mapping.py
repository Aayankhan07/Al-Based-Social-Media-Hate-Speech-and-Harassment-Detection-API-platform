"""Label mappings from external moderators to our four labels (spec 12).

MAPPING_DOC is published with the benchmark so the comparison is reproducible.
"""

import re
from collections.abc import Mapping

THRESHOLD = 0.5
DETOXIFY_KEYS = ("identity_attack", "threat", "insult", "toxicity")
SHIELDGEMMA_POLICIES = ("hate", "harassment", "dangerous", "sexual")
_CATEGORY = re.compile(r"\bS(\d{1,2})\b")

MAPPING_DOC = {
    "ours": "direct",
    "baseline": "direct",
    "detoxify": (
        "identity_attack >= 0.5 -> hate; threat or insult >= 0.5 -> harassment; "
        "toxicity >= 0.5 -> offensive; else neutral"
    ),
    "llama_guard_3": (
        "unsafe with S10 (hate) -> hate; unsafe with S1 or S2 (violent / non-violent crimes) "
        "-> harassment; any other unsafe -> offensive; safe -> neutral; unparseable output "
        "-> neutral (counted in parse_errors)"
    ),
    "shieldgemma": (
        "P(Yes) >= 0.5 for the hate policy -> hate; for the harassment policy -> harassment; "
        "for the dangerous or sexual policy -> offensive; else neutral"
    ),
}


def detoxify_label(scores: Mapping[str, float], t: float = THRESHOLD) -> str:
    missing = [k for k in DETOXIFY_KEYS if k not in scores]
    if missing:
        raise KeyError(f"Detoxify scores missing {missing}")
    if scores["identity_attack"] >= t:
        return "hate"
    if scores["threat"] >= t or scores["insult"] >= t:
        return "harassment"
    if scores["toxicity"] >= t:
        return "offensive"
    return "neutral"


def parse_llama_guard(output: str) -> tuple[bool, list[str]]:
    """Verdict `safe` or `unsafe`, then categories such as `S1,S10` (same line or the next)."""
    text = output.strip()
    if not text:
        raise ValueError("empty Llama Guard output")
    verdict, _, after = text.partition(next(iter(re.findall(r"\s", text)), " "))
    verdict = verdict.lower()
    if verdict == "safe":
        return False, []
    if verdict != "unsafe":
        raise ValueError(f"unexpected Llama Guard output: {output[:80]!r}")
    return True, [f"S{n}" for n in _CATEGORY.findall(after)]


def llama_guard_label(output: str) -> str:
    unsafe, cats = parse_llama_guard(output)
    if not unsafe:
        return "neutral"
    if "S10" in cats:
        return "hate"
    # DECISION: the output names categories only, not whether a person is targeted (spec 12
    # says "with person target"), so every S1/S2 counts as harassment.
    if "S1" in cats or "S2" in cats:
        return "harassment"
    return "offensive"


def shieldgemma_label(probs: Mapping[str, float], t: float = THRESHOLD) -> str:
    if probs["hate"] >= t:
        return "hate"
    if probs["harassment"] >= t:
        return "harassment"
    if probs["dangerous"] >= t or probs["sexual"] >= t:
        return "offensive"
    return "neutral"
