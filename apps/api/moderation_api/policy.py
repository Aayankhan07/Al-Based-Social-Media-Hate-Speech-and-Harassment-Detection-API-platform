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


# First word of a phrase -> one pattern with every phrase that can start with it.
Phrases = dict[str, re.Pattern]

_WORD = re.compile(r"\w+")


def _load_patterns(*names: str) -> Phrases:
    """Whole-word, case-insensitive patterns. Terms pass through the same normaliser as the
    text, so a folded spelling ("qatal" -> "qatl") still matches."""
    lines = [t for n in names for t in (_LEXICONS / n).read_text(encoding="utf-8").splitlines()]
    return _compile([t for t in lines if t.strip() and not t.startswith("#")])


def _compile(lines: list[str]) -> Phrases:
    """One phrase per line. "a|b" accepts either word; any run of spaces separates words."""
    bodies: dict[str, list[str]] = {}
    for term in sorted({normalize(t.strip()).lower() for t in lines}):
        words = [w.split("|") for w in term.split()]
        body = r"\s+".join("(?:" + "|".join(map(re.escape, w)) + ")" for w in words)
        for first in {_WORD.match(alt).group() for alt in words[0]}:
            bodies.setdefault(first, []).append(body)
    return {
        first: re.compile(rf"(?<!\w)(?:{'|'.join(b)})(?!\w)", re.IGNORECASE)
        for first, b in bodies.items()
    }


_THREAT = _load_patterns("threat.txt")
# Phrases that count even when the model sees nothing wrong.
_SURE_THREAT = _load_patterns("threat_implicit.txt", "threat_direct.txt")
_SLUR = _load_patterns("slur.txt")


class PolicyDecision(BaseModel):
    policy_category: Category
    severity: Severity
    recommended_action: Action
    needs_review: bool


def _matches(phrases: Phrases, text: str) -> bool:
    t = text.replace("’", "'")
    # One pass over the words: searching for every phrase in turn is slow on a long thread.
    for m in _WORD.finditer(t):
        p = phrases.get(m.group().lower())
        if p and p.match(t, m.start()):
            return True
    return False


def threat_wording(normalized_text: str) -> bool:
    """Any term of the threat lexicons, whatever label and policy category the text got."""
    return _matches(_THREAT, normalized_text) or _matches(_SURE_THREAT, normalized_text)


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
    sure_threat = _matches(_SURE_THREAT, normalized_text)
    if label in ("neutral", "offensive") and sure_threat:
        # DECISION: a known threat phrase is never allowed, even if the model saw only
        # insult or nothing; a reviewer decides.
        return PolicyDecision(
            policy_category="threat",
            severity="medium",
            recommended_action="escalate",
            needs_review=True,
        )
    threat = label != "neutral" and (sure_threat or _matches(_THREAT, normalized_text))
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
