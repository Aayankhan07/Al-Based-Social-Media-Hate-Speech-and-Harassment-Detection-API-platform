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


def again(label, scores):
    """Stands in for the second model run on the text without the allowed words."""

    def rerun(rest):
        return decide(label, scores, [], rest), label, scores

    return rerun


HARMLESS = again("neutral", s(neutral=0.97, offensive=0.03))
HARMFUL = again("offensive", s(offensive=0.8, neutral=0.2))


def test_allowed_word_lifts_the_flag_only_when_the_rest_is_harmless():
    scores = s(offensive=0.8, neutral=0.2)
    pol = decide("offensive", scores, [], "gay pride march")
    rules = KeyRules(allow_words=("gay",))
    ok = apply_rules(pol, "offensive", scores, "gay pride march", rules, rerun=HARMLESS)
    assert (ok.policy.recommended_action, ok.policy.severity) == ("allow", "none")
    assert (ok.rules_applied, ok.matched_words) == (["allow_words"], ["gay"])
    bad = apply_rules(pol, "offensive", scores, "gay pride march", rules, rerun=HARMFUL)
    assert bad.policy == pol and bad.rules_applied == []


def test_the_model_runs_again_only_when_it_can_matter():
    def boom(rest):
        raise AssertionError("no second run expected")

    rules = KeyRules(allow_words=("gay",))
    calm, rude = s(neutral=0.97), s(offensive=0.8, neutral=0.2)
    apply_rules(decide("neutral", calm, [], "gay"), "neutral", calm, "gay", rules, rerun=boom)
    pol = decide("offensive", rude, [], "damn")
    apply_rules(pol, "offensive", rude, "damn", rules, rerun=boom)
    only = apply_rules(pol, "offensive", rude, "gay!", rules, rerun=boom)  # nothing is left
    assert only.policy.recommended_action == "allow"


def test_allowed_words_respect_high_strictness_in_both_directions():
    rules = KeyRules("high", allow_words=("gay",))
    mild = s(offensive=0.65, neutral=0.35)
    pol = decide("offensive", mild, [], "gay dumb")
    out = apply_rules(pol, "offensive", mild, "gay dumb", rules, rerun=again("offensive", mild))
    assert out.policy.recommended_action == "flag"  # "dumb" alone is flagged at high too
    unsure = s(neutral=0.7, offensive=0.3)
    pol = decide("neutral", unsure, [], "gay march")
    out = apply_rules(pol, "neutral", unsure, "gay march", rules, rerun=HARMLESS)
    assert (out.policy.recommended_action, out.policy.policy_category) == ("allow", "none")


@pytest.mark.parametrize("rules", [KeyRules(allow_words=("kill",)), KeyRules("low")])
def test_no_rule_hides_a_threat_word_even_when_the_label_is_only_offensive(rules):
    scores = s(offensive=0.72, neutral=0.28)
    pol = decide("offensive", scores, [], "someone should kill him")
    out = apply_rules(pol, "offensive", scores, "someone should kill him", rules, rerun=HARMLESS)
    assert out.policy == pol and pol.recommended_action == "flag"


def test_a_blocked_word_wins_over_an_allowed_one():
    both = KeyRules(allow_words=("gay",), block_words=("march",))
    scores = s(offensive=0.8, neutral=0.2)
    pol = decide("offensive", scores, [], "gay march")
    out = apply_rules(pol, "offensive", scores, "gay march", both, rerun=HARMLESS)
    assert out.policy.recommended_action == "flag"


@pytest.mark.parametrize("inside_longer_words", [False, True])
def test_full_word_lists_stay_fast_on_a_full_thread(inside_longer_words):
    import itertools
    import time

    pairs = ("".join(p) for p in itertools.product("bcdfghjklmnpqrst", repeat=2))
    words = tuple(itertools.islice(pairs, 200))
    unit = "ordinary text "
    if inside_longer_words:  # every listed word occurs, but never as a whole word
        unit = " ".join(f"x{w}x" for w in words) + " "
    text = unit * (2_000_000 // len(unit))
    pol = decide("neutral", s(neutral=1.0), [], "x")
    t = time.perf_counter()
    out = apply_rules(pol, "neutral", s(neutral=1.0), text, KeyRules(block_words=words))
    assert time.perf_counter() - t < 5
    assert out.matched_words == []


def test_phrases_and_symbols_still_match():
    def found(text, *words):
        rules = KeyRules(block_words=words)
        return apply_rules(
            decide("neutral", s(neutral=1.0), [], text), "neutral", s(neutral=1.0), text, rules
        ).matched_words

    assert found("go to hell!", "to hell") == ["to hell"]
    assert found("hell to go", "to hell") == []
    assert found("a well-known so-and-so", "so-and-so") == ["so-and-so"]
    assert found("he said (idiot)", "idiot") == ["idiot"]


def test_an_allowed_word_does_not_clear_threat_wording_the_model_missed():
    unsure = s(neutral=0.6, harassment=0.4)
    pol = decide("neutral", unsure, [], "someone should kill him")
    rules = KeyRules("high", allow_words=("kill",))
    out = apply_rules(pol, "neutral", unsure, "someone should kill him", rules, rerun=HARMLESS)
    assert out.policy.recommended_action == "flag"


def test_strip_words():
    rules = KeyRules(allow_words=("gay",))
    assert strip_words("gay pride, Gay!", rules.allowed).split() == ["pride,", "!"]
    assert strip_words("nothing here", rules.allowed) is None


def test_policy_decision_is_not_mutated():
    pol = PolicyDecision(
        policy_category="none", severity="none", recommended_action="allow", needs_review=False
    )
    apply_rules(pol, "neutral", s(neutral=1.0), "bad", KeyRules(block_words=("bad",)))
    assert pol.recommended_action == "allow"
