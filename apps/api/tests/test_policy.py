import time

import pytest

from moderation_api.normalize import normalize
from moderation_api.policy import decide, threat_wording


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


def test_image_is_removed_only_when_the_text_model_agrees():
    from moderation_api.policy import decide_image

    scores = s(hate=0.95, neutral=0.05)
    both = decide_image("hate", scores, ["religion"], "they are vermin", text_label="hate")
    assert (both.severity, both.recommended_action) == ("critical", "remove")
    for text_label in ("neutral", None):
        d = decide_image("hate", scores, [], "my shadow is black", text_label=text_label)
        assert (d.severity, d.recommended_action, d.needs_review) == ("critical", "escalate", True)


def test_image_category_is_slur_only_when_a_listed_slur_is_in_the_text(monkeypatch):
    import moderation_api.policy as policy

    monkeypatch.setattr(policy, "_SLUR", policy._compile(["badslur"]))
    scores = s(hate=0.7, neutral=0.3)
    hit = policy.decide_image("hate", scores, [], "you badslur", text_label="hate")
    miss = policy.decide_image("hate", scores, [], "my shadow is black", text_label="hate")
    assert (hit.policy_category, miss.policy_category) == ("slur", "unspecified")


def test_image_policy_keeps_the_other_rules():
    from moderation_api.policy import decide_image

    for label, scores, text in [
        ("neutral", s(neutral=0.97), "hi"),
        ("offensive", s(offensive=0.8, neutral=0.2), "damn"),
        ("neutral", s(neutral=0.97), "i know where you live"),
    ]:
        assert decide_image(label, scores, [], text, text_label=None) == decide(
            label, scores, [], text
        )


NEUTRAL = {"hate": 0.0, "offensive": 0.01, "harassment": 0.0, "neutral": 0.99}


@pytest.mark.parametrize(
    "text",
    [
        "i will kill you",
        "I'm gonna kill you",
        "I am going to burn your house down",
        "i'll break your legs",
        "you will not be alive tomorrow",
        "i will rape you",
        "tumhara ghar jala dunga",
        "teri taangein tor dunga",
        "tum kal ka sooraj nahin dekho ge",
        "tere poore khandan ko khatam kar doonga",
        "tere chehre pe tezab phenk dunga",
        "تمہارا گھر جلا دوں گا",
        "تیری ہڈیاں توڑ دوں گا",
        "تم کل کا سورج نہیں دیکھو گے",
        "تیرے پورے خاندان کو ختم کر دوں گا",
        "دیکھ لینا تیرا کیا حال کرتا ہوں",
        "we will murder your family",
        "main tumhe jaan se maar dunga",
        "mein tumhein jan se mar doonga",
        "tujhe jaan  se maar denge",
        "tum ko maar dun ga",
        "tumhe goli maar dunga",
        "tujhe zinda nahin chorunga",
        "میں تمہیں جان سے مار دوں گا",
        "تجھے مار دونگا",
        "تمہیں زندہ نہیں چھوڑیں گے",
    ],
)
def test_direct_death_threat_is_never_allowed(text):
    for label in ("neutral", "offensive"):
        scores = NEUTRAL if label == "neutral" else {**NEUTRAL, "neutral": 0.01, "offensive": 0.99}
        d = decide(label, scores, [], normalize(text))
        assert (d.policy_category, d.recommended_action, d.needs_review) == (
            "threat",
            "escalate",
            True,
        )


@pytest.mark.parametrize(
    "text",
    [
        "this workout is going to kill me",
        "i will shoot you an email",
        "smoking will kill you",
        "police ne daku ko jaan se maar diya",
        "jaan se maarne ki dhamki mili",
        "kal match mein chakka maar dunga",
        "main apna purana ghar bech dunga",
        "kal ka suraj kab nikle ga",
        "kaam khatam kar dunga",
        "main record tor dunga",
        "my house burned down last year",
        "i will break your record",
        "یہ ویڈیو دیکھ لینا",
        "میں کام ختم کر دوں گا",
        "ہم نے مچھر مار دیے",
        "قتل کے ملزم کو گرفتار کر لیا گیا",
    ],
)
def test_ordinary_talk_about_killing_stays_allowed(text):
    assert decide("neutral", NEUTRAL, [], normalize(text)).recommended_action == "allow"


@pytest.mark.parametrize("unit", ["ordinary weather ", "i will tumhe jaan se goli maar تمہیں "])
def test_threat_lists_stay_fast_on_a_full_thread(unit):
    text = unit * (2_000_000 // len(unit))
    t = time.perf_counter()
    assert not threat_wording(text)
    assert time.perf_counter() - t < 4
    assert threat_wording(text + "i will kill you")
