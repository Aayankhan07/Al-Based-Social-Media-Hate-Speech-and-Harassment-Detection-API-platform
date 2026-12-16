import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from moderation_api.detectors.base import Label, TargetGroup
from moderation_api.normalize import normalize

Severity = Literal["none", "low", "medium", "high", "critical"]
Action = Literal["allow", "flag", "limit", "remove", "escalate"]
Category = Literal[
    "threat",
    "slur",
    "dehumanisation",
    "incitement",
    "targeted_abuse",
    "profanity",
    "custom_word",
    "unspecified",
    "none",
]

_LEXICONS = Path(__file__).parent / "lexicons"


def _load_patterns(name: str) -> tuple[re.Pattern, ...]:
    """Whole-word, case-insensitive patterns. Terms pass through the same normaliser as the
    text, so a folded spelling ("qatal" -> "qatl") still matches."""
    lines = (_LEXICONS / name).read_text(encoding="utf-8").splitlines()
    return _compile([t for t in lines if t.strip() and not t.startswith("#")])


def _compile(lines: list[str]) -> tuple[re.Pattern, ...]:
    terms = {normalize(t.strip()).lower() for t in lines}
    return tuple(re.compile(rf"(?<!\w){re.escape(t)}(?!\w)", re.IGNORECASE) for t in sorted(terms))


_THREAT = _load_patterns("threat.txt")
_IMPLICIT_THREAT = _load_patterns("threat_implicit.txt")
_SLUR = _load_patterns("slur.txt")


class PolicyDecision(BaseModel):
    policy_category: Category
    severity: Severity
    recommended_action: Action
    needs_review: bool


def _matches(patterns: tuple[re.Pattern, ...], text: str) -> bool:
    t = text.replace("’", "'")
    return any(p.search(t) for p in patterns)


def mentions_threat(label: Label, normalized_text: str) -> bool:
    """A harmful text with threat wording, whatever policy category it got."""
    return label != "neutral" and (
        _matches(_THREAT, normalized_text) or _matches(_IMPLICIT_THREAT, normalized_text)
    )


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
    implicit = _matches(_IMPLICIT_THREAT, normalized_text)
    if label in ("neutral", "offensive") and implicit:
        # DECISION: a known threat phrase is never allowed, even if the model saw only
        # insult or nothing; a reviewer decides.
        return PolicyDecision(
            policy_category="threat",
            severity="medium",
            recommended_action="escalate",
            needs_review=True,
        )
    threat = label != "neutral" and (implicit or _matches(_THREAT, normalized_text))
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


def decide_image(
    label: Label,
    scores: dict[Label, float],
    target_groups: list[TargetGroup],
    normalized_text: str,
    *,
    text_label: str | None,
    sample_hit: bool = False,
) -> PolicyDecision:
    """`decide` for images, with two extra rules. `text_label` is the text model's own label for
    the words in the image (None when there are none)."""
    pol = decide(label, scores, target_groups, normalized_text, sample_hit=sample_hit)
    if pol.policy_category == "slur" and not _matches(_SLUR, normalized_text):
        pol.policy_category = "unspecified"
    if pol.recommended_action == "remove" and text_label in (None, "neutral"):
        # DECISION: the image model alone is not reliable enough to recommend removal.
        pol.recommended_action = "escalate"
        pol.needs_review = True
    return pol
