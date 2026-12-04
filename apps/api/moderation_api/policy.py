from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from moderation_api.detectors.base import Label, TargetGroup

Severity = Literal["none", "low", "medium", "high", "critical"]
Action = Literal["allow", "flag", "limit", "remove", "escalate"]
Category = Literal[
    "threat", "slur", "dehumanisation", "incitement", "targeted_abuse", "profanity", "none"
]

_LEXICON_PATH = Path(__file__).parent / "lexicons" / "threat.txt"
_THREAT_TERMS: tuple[str, ...] = tuple(
    line.strip().lower()
    for line in _LEXICON_PATH.read_text(encoding="utf-8").splitlines()
    if line.strip()
)


class PolicyDecision(BaseModel):
    policy_category: Category
    severity: Severity
    recommended_action: Action
    needs_review: bool


def _has_threat(text: str) -> bool:
    t = text.lower()
    return any(term in t for term in _THREAT_TERMS)


def _category(label: Label, conf: float, targets: list[TargetGroup], threat: bool) -> Category:
    if label == "neutral":
        return "none"
    if label == "offensive":
        return "profanity"
    if threat:
        return "threat"
    if label == "harassment":
        return "targeted_abuse"
    if targets:
        return "dehumanisation" if conf >= 0.85 else "slur"
    return "slur"


def _severity(label: Label, conf: float, category: Category) -> Severity:
    if category == "threat":
        return "critical"
    if label == "neutral":
        return "none"
    if label == "offensive":
        return "low" if conf < 0.7 else "medium"
    if label == "harassment":
        return "medium" if conf < 0.6 else "high"
    if conf < 0.6:
        return "medium"
    if conf < 0.85:
        return "high"
    return "critical"


_ACTION: dict[Severity, Action] = {
    "none": "allow",
    "low": "allow",
    "medium": "flag",
    "high": "limit",
    "critical": "remove",
}


def decide(
    label: Label,
    scores: dict[Label, float],
    target_groups: list[TargetGroup],
    normalized_text: str,
    *,
    sample_hit: bool = False,
) -> PolicyDecision:
    conf = scores[label]
    threat = label != "neutral" and _has_threat(normalized_text)
    category = _category(label, conf, target_groups, threat)
    severity = _severity(label, conf, category)
    action: Action = _ACTION[severity]
    if label != "neutral" and 0.4 <= conf < 0.6:
        action = "escalate"
    needs_review = (
        action in ("escalate", "remove") or (label != "neutral" and conf < 0.6) or sample_hit
    )
    return PolicyDecision(
        policy_category=category,
        severity=severity,
        recommended_action=action,
        needs_review=needs_review,
    )
