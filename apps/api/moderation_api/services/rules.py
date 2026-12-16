"""Per-key rules applied after the policy engine: strictness, blocked words, allowed words.

The model's label and scores are never changed; only severity, category and action are."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

from moderation_api.detectors.base import Label
from moderation_api.normalize import normalize
from moderation_api.policy import PolicyDecision, threat_wording

# Chosen on the dev split, 500 texts per dataset (docs/spec/09-review-governance.md).
LOW_MIN_CONFIDENCE = 0.75
HIGH_MIN_HARM = 0.25

Words = tuple[tuple[str, str], ...]  # (as written by the owner, as compared)


def word_key(word: str) -> str:
    """How a listed word is compared: normalised like the text, case-insensitive."""
    return normalize(word).strip().lower()


@dataclass(frozen=True)
class KeyRules:
    strictness: str = "medium"
    block_words: tuple[str, ...] = ()
    allow_words: tuple[str, ...] = ()

    # Computed once per key-cache entry, not per request.
    @cached_property
    def blocked(self) -> Words:
        return tuple((w, word_key(w)) for w in self.block_words)

    @cached_property
    def allowed(self) -> Words:
        return tuple((w, word_key(w)) for w in self.allow_words)


@dataclass(frozen=True)
class RuleResult:
    policy: PolicyDecision
    rules_applied: list[str] = field(default_factory=list)
    matched_words: list[str] = field(default_factory=list)


_TOKEN = re.compile(r"\w+")


def _pattern(key: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(key)}(?!\w)", re.IGNORECASE)


def _find(normalized_text: str, words: Words) -> Words:
    if not words:
        return ()
    # One regex search per listed word took half a minute for 200 words on a full thread (2 million
    # characters). A listed word can only match if all its parts are whole words of the text.
    lowered = normalized_text.lower()
    tokens = set(_TOKEN.findall(lowered))
    return tuple(
        (w, k)
        for w, k in words
        if tokens.issuperset(_TOKEN.findall(k))
        and k in lowered
        and _pattern(k).search(normalized_text)
    )


def strip_words(normalized_text: str, words: Words) -> str | None:
    """The text without the listed words, or None when none of them occurs."""
    found = _find(normalized_text, words)
    if not found:
        return None
    for _, key in found:
        normalized_text = _pattern(key).sub(" ", normalized_text)
    return normalized_text


def _lift(pol: PolicyDecision, label: Label) -> PolicyDecision:
    update = {"severity": "none", "recommended_action": "allow"}
    if label == "neutral":
        update["policy_category"] = "none"
    return pol.model_copy(update=update)


def _raise_to_flag(pol: PolicyDecision, category: str) -> PolicyDecision:
    update = {"severity": "medium", "recommended_action": "flag"}
    if pol.policy_category == "none":
        update["policy_category"] = category
    return pol.model_copy(update=update)


def _strict(
    pol: PolicyDecision, label: Label, scores: dict[Label, float], strictness: str, threat: bool
) -> PolicyDecision:
    allowed = pol.recommended_action == "allow"
    harmful = label != "neutral"
    if strictness == "low" and harmful and not threat and not allowed:
        if scores[label] < LOW_MIN_CONFIDENCE:
            return _lift(pol, label)
    if strictness == "high" and allowed and (harmful or 1 - scores["neutral"] >= HIGH_MIN_HARM):
        return _raise_to_flag(pol, "unspecified")
    return pol


def apply_rules(
    pol: PolicyDecision,
    label: Label,
    scores: dict[Label, float],
    normalized_text: str,
    rules: KeyRules,
    *,
    rerun: Callable[[str], tuple[PolicyDecision, Label, dict[Label, float]]] | None = None,
) -> RuleResult:
    """Strictness first, then allowed words, then blocked words (so a blocked word wins).
    Nothing here hides a threat.

    `rerun` scores a text again and returns its policy decision, label and scores. It is called at
    most once, with the text that is left without the allowed words; None turns allowed words
    off."""
    applied: list[str] = []
    matched: list[str] = []
    wording = threat_wording(normalized_text)
    threat = pol.policy_category == "threat" or (wording and label != "neutral")
    strict = _strict(pol, label, scores, rules.strictness, threat)
    if strict is not pol:
        pol = strict
        applied.append("strictness")
    if rerun is not None and not threat and not wording and pol.recommended_action != "allow":
        rest = strip_words(normalized_text, rules.allowed)
        if rest is not None and _harmless(rest, rules, rerun):
            pol = _lift(pol, label)
            applied.append("allow_words")
            matched += [w for w, _ in _find(normalized_text, rules.allowed)]
    blocked = _find(normalized_text, rules.blocked)
    if blocked:
        applied.append("block_words")
        matched += [w for w, _ in blocked]
        if pol.recommended_action == "allow":
            pol = _raise_to_flag(pol, "custom_word")
    return RuleResult(pol, applied, matched)


def _harmless(rest: str, rules: KeyRules, rerun) -> bool:
    if not any(c.isalnum() for c in rest):
        return True
    pol, label, scores = rerun(rest)
    threat = pol.policy_category == "threat"  # the caller ruled out threat wording
    return _strict(pol, label, scores, rules.strictness, threat).recommended_action == "allow"
