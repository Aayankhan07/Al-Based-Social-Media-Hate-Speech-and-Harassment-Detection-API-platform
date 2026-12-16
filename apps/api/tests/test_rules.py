import pytest

from moderation_api.policy import PolicyDecision, decide
from moderation_api.services.rules import KeyRules, apply_rules, strip_words


def s(**kw):
    return {"hate": 0.0, "offensive": 0.0, "harassment": 0.0, "neutral": 0.0, **kw}


def run(label, scores, text, **kw):
    pol = decide(label, scores, [], text)
    return apply_rules(pol, label, scores, text, KeyRules(**kw))


def test_default_rules_change_nothing():
    scores = s(hate=0.9, neutral=0.1)
    pol = decide("hate", scores, [], "x")
    out = apply_rules(pol, "hate", scores, "x", KeyRules())
    assert out.policy == pol and out.rules_applied == [] and out.matched_words == []


def test_low_strictness_allows_an_unsure_flag_but_keeps_it_for_review():
    out = run("harassment", s(harassment=0.55, neutral=0.45), "you lot", strictness="low")
    assert (out.policy.recommended_action, out.policy.severity) == ("allow", "none")
    assert out.policy.needs_review is True  # our own quality check is not switched off
    assert out.rules_applied == ["strictness"]
    sure = run("harassment", s(harassment=0.8, neutral=0.2), "you lot", strictness="low")
    assert sure.policy.recommended_action == "limit" and sure.rules_applied == []


@pytest.mark.parametrize("text", ["i will kill you", "i know where you live"])
def test_low_strictness_never_hides_a_threat(text):
    out = run("harassment", s(harassment=0.55, neutral=0.45), text, strictness="low")
    assert out.policy.policy_category == "threat"
    assert out.policy.recommended_action != "allow"


def test_high_strictness_flags_borderline_and_mild_content():
    out = run("neutral", s(neutral=0.7, offensive=0.3), "hm", strictness="high")
    assert (out.policy.recommended_action, out.policy.severity) == ("flag", "medium")
    assert out.policy.policy_category == "unspecified"
    assert out.rules_applied == ["strictness"]
    mild = run("offensive", s(offensive=0.65, neutral=0.35), "damn", strictness="high")
    assert (mild.policy.recommended_action, mild.policy.policy_category) == ("flag", "profanity")
    clean = run("neutral", s(neutral=0.97, offensive=0.03), "hi", strictness="high")
    assert clean.policy.recommended_action == "allow" and clean.rules_applied == []


def test_block_word_flags_neutral_text_and_never_lowers_an_action():
    out = run("neutral", s(neutral=0.97), "tum bewakoof ho", block_words=("Bewakoof",))
    assert (out.policy.recommended_action, out.policy.severity) == ("flag", "medium")
    assert out.policy.policy_category == "custom_word"
    assert (out.rules_applied, out.matched_words) == (["block_words"], ["Bewakoof"])
    worse = run("hate", s(hate=0.95, neutral=0.05), "bewakoof", block_words=("bewakoof",))
    assert worse.policy.recommended_action == "remove"
    assert worse.policy.policy_category == "slur"


def test_block_words_match_whole_words_phrases_and_urdu():
    assert run("neutral", s(neutral=1.0), "class", block_words=("ass",)).matched_words == []
    assert run("neutral", s(neutral=1.0), "go to hell now", block_words=("to hell",)).matched_words
    assert run("neutral", s(neutral=1.0), "تم بیوقوف ہو", block_words=("بیوقوف",)).matched_words


def test_allowed_word_lifts_the_flag_only_when_the_rest_is_harmless():
    scores = s(offensive=0.8, neutral=0.2)
    pol = decide("offensive", scores, [], "gay pride march")
    rules = KeyRules(allow_words=("gay",))
    ok = apply_rules(pol, "offensive", scores, "gay pride march", rules, rest_is_harmless=True)
    assert (ok.policy.recommended_action, ok.policy.severity) == ("allow", "none")
    assert (ok.rules_applied, ok.matched_words) == (["allow_words"], ["gay"])
    bad = apply_rules(pol, "offensive", scores, "gay pride march", rules, rest_is_harmless=False)
    assert bad.policy == pol and bad.rules_applied == []


def test_allowed_word_never_hides_a_threat_and_a_blocked_word_wins():
    scores = s(harassment=0.9, neutral=0.1)
    pol = decide("harassment", scores, [], "i will kill you")
    rules = KeyRules(allow_words=("kill",))
    out = apply_rules(pol, "harassment", scores, "i will kill you", rules, rest_is_harmless=True)
    assert out.policy.recommended_action == "remove"
    both = KeyRules(allow_words=("gay",), block_words=("march",))
    scores = s(offensive=0.8, neutral=0.2)
    pol = decide("offensive", scores, [], "gay march")
    out = apply_rules(pol, "offensive", scores, "gay march", both, rest_is_harmless=True)
    assert out.policy.recommended_action == "flag"


def test_strip_words():
    assert strip_words("gay pride, Gay!", ("gay",)).split() == ["pride,", "!"]
    assert strip_words("nothing here", ("gay",)) is None  # no match: no second model run


def test_policy_decision_is_not_mutated():
    pol = PolicyDecision(
        policy_category="none", severity="none", recommended_action="allow", needs_review=False
    )
    apply_rules(pol, "neutral", s(neutral=1.0), "bad", KeyRules(block_words=("bad",)))
    assert pol.recommended_action == "allow"
