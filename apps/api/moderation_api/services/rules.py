"""Per-key rules applied after the policy engine: strictness, blocked words, allowed words.

The model's label and scores are never changed; only severity, category and action are."""

import re
from dataclasses import dataclass, field
from functools import lru_cache

from moderation_api.detectors.base import Label
from moderation_api.normalize import normalize
from moderation_api.policy import PolicyDecision

STRICTNESS = ("low", "medium", "high")
# Chosen on the dev split, 500 texts per dataset (docs/spec/09-review-governance.md).
LOW_MIN_CONFIDENCE = 0.75
HIGH_MIN_HARM = 0.25


@dataclass(frozen=True)
class KeyRules:
    strictness: str = "medium"
    block_words: tuple[str, ...] = ()
    allow_words: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuleResult:
    policy: PolicyDecision
    rules_applied: list[str] = field(default_factory=list)
    matched_words: list[str] = field(default_factory=list)


def word_key(word: str) -> str:
    """How a listed word is compared: normalised like the text, case-insensitive."""
    return normalize(word).strip().lower()


@lru_cache(maxsize=4096)
def _pattern(word: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(word_key(word))}(?!\w)", re.IGNORECASE)


def find_words(normalized_text: str, words: tuple[str, ...]) -> list[str]:
    return [w for w in words if _pattern(w).search(normalized_text)]


def strip_words(normalized_text: str, words: tuple[str, ...]) -> str | None:
    """The text without the listed words, or None when none of them occurs."""
    found = find_words(normalized_text, words)
    if not found:
        return None
    for w in found:
        normalized_text = _pattern(w).sub(" ", normalized_text)
    return normalized_text


def _lift(pol: PolicyDecision) -> PolicyDecision:
    return pol.model_copy(update={"severity": "none", "recommended_action": "allow"})


def _raise_to_flag(pol: PolicyDecision, category: str) -> PolicyDecision:
    update = {"severity": "medium", "recommended_action": "flag"}
    if pol.policy_category == "none":
        update["policy_category"] = category
    return pol.model_copy(update=update)


def apply_rules(
    pol: PolicyDecision,
    label: Label,
    scores: dict[Label, float],
    normalized_text: str,
    rules: KeyRules,
    *,
    rest_is_harmless: bool = False,
) -> RuleResult:
    """Strictness first, then allowed words, then blocked words (so a blocked word wins).
    Nothing here hides a threat. `rest_is_harmless`: the model found the text harmless once the
    allowed words were taken out (the caller checks, because it needs the model)."""
    applied: list[str] = []
    matched: list[str] = []
    threat = pol.policy_category == "threat"
    harmful = label != "neutral"
    if rules.strictness == "low" and harmful and not threat:
        if scores[label] < LOW_MIN_CONFIDENCE and pol.recommended_action != "allow":
            pol = _lift(pol)
            applied.append("strictness")
    elif rules.strictness == "high" and pol.recommended_action == "allow":
        if harmful or 1 - scores["neutral"] >= HIGH_MIN_HARM:
            pol = _raise_to_flag(pol, "unspecified")
            applied.append("strictness")
    if rest_is_harmless and not threat and pol.recommended_action != "allow":
        pol = _lift(pol)
        applied.append("allow_words")
        matched += find_words(normalized_text, rules.allow_words)
    blocked = find_words(normalized_text, rules.block_words)
    if blocked:
        applied.append("block_words")
        matched += blocked
        if pol.recommended_action == "allow":
            pol = _raise_to_flag(pol, "custom_word")
    return RuleResult(pol, applied, matched)
