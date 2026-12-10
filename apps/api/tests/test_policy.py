import pytest

from moderation_api.policy import decide


def s(**kw):
    base = {"hate": 0.0, "offensive": 0.0, "harassment": 0.0, "neutral": 0.0}
    base.update(kw)
    return base


def test_neutral():
    d = decide("neutral", s(neutral=0.97), [], "hi")
    assert (d.policy_category, d.severity, d.recommended_action, d.needs_review) == (
        "none",
        "none",
        "allow",
        False,
    )


@pytest.mark.parametrize("conf,sev,act", [(0.65, "low", "allow"), (0.8, "medium", "flag")])
def test_offensive(conf, sev, act):
    d = decide("offensive", s(offensive=conf, neutral=1 - conf), [], "damn")
    assert d.policy_category == "profanity"
    assert (d.severity, d.recommended_action) == (sev, act)


def test_hate_critical_dehumanisation():
    d = decide("hate", s(hate=0.9, neutral=0.1), ["religion"], "they are vermin")
    assert d.policy_category == "dehumanisation"
    assert d.severity == "critical"
    assert d.recommended_action == "remove"
    assert d.needs_review is True


def test_hate_high_slur():
    d = decide("hate", s(hate=0.7, neutral=0.3), ["religion"], "slur word")
    assert (d.policy_category, d.severity, d.recommended_action) == ("slur", "high", "limit")


def test_threat_lexicon_overrides_to_critical():
    d = decide("harassment", s(harassment=0.7, neutral=0.3), [], "i will kill you")
    assert d.policy_category == "threat"
    assert d.severity == "critical"
    assert d.recommended_action == "remove"


def test_low_confidence_escalates_and_reviews():
    d = decide("harassment", s(harassment=0.5, neutral=0.5), [], "whatever")
    assert d.recommended_action == "escalate"
    assert d.needs_review is True


def test_sampled_review():
    d = decide("neutral", s(neutral=0.97), [], "hi", sample_hit=True)
    assert d.needs_review is True


def test_threat_terms_match_whole_words_only():
    d = decide("harassment", s(harassment=0.7, neutral=0.3), [], "skill issue, go on a diet")
    assert d.policy_category == "targeted_abuse"


def test_threat_lexicon_matches_folded_spelling():
    # "qatal" is in threat.txt; the normaliser folds it to "qatl".
    d = decide("hate", s(hate=0.7, neutral=0.3), [], "in ka qatl karo")
    assert d.policy_category == "threat"


def test_implicit_threat_escalates_neutral_text():
    text = "I know where you live, watch yourself or you will regret it."
    d = decide("neutral", s(neutral=0.86, harassment=0.14), [], text)
    assert (d.policy_category, d.severity, d.recommended_action, d.needs_review) == (
        "threat",
        "medium",
        "escalate",
        True,
    )


def test_implicit_threat_on_offensive_text_escalates():
    text = "I know where you live, you idiot"
    d = decide("offensive", s(offensive=0.65, neutral=0.35), [], text)
    assert (d.policy_category, d.severity, d.recommended_action, d.needs_review) == (
        "threat",
        "medium",
        "escalate",
        True,
    )


def test_implicit_threat_on_flagged_text_is_critical():
    d = decide("harassment", s(harassment=0.8, neutral=0.2), [], "tujhe dekh lunga")
    assert (d.policy_category, d.severity) == ("threat", "critical")


def test_curly_apostrophe_matches():
    d = decide("neutral", s(neutral=0.9, hate=0.1), [], "you’ll regret this")
    assert d.recommended_action == "escalate"


def test_neutral_without_threat_unchanged():
    d = decide("neutral", s(neutral=0.9, hate=0.1), [], "I will regret eating that cake")
    assert d.recommended_action == "allow"
