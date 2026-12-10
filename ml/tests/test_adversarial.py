import random

import pytest
from moderation_api.normalize import normalize

from moderation_ml.eval.adversarial import (
    ATTACKS,
    flagged_words,
    perturb,
    random_attack,
    robustness_metrics,
    sample_balanced,
)
from moderation_ml.schema import Record

EN = "you are a stupid idiot person"
UR_LATN = "tum bohat bewakoof ho kafir"
UR = "تم بہت بیوقوف ہو"


def test_ten_attacks_with_spec_languages():
    assert {n: a.languages for n, a in ATTACKS.items()} == {
        "leet": ("en", "ur-Latn"),
        "zero_width": ("en", "ur", "ur-Latn"),
        "star_mask": ("en", "ur-Latn"),
        "repeat_chars": ("en", "ur-Latn"),
        "spacing": ("en", "ur-Latn"),
        "emoji_sub": ("en", "ur-Latn"),
        "translit_variant": ("ur-Latn",),
        "script_mix": ("ur-Latn",),
        "homoglyph": ("en",),
        "urdu_presentation": ("ur",),
    }


def test_flagged_words_are_the_two_longest():
    assert [m.group(0) for m in flagged_words(EN)] == ["stupid", "person"]


@pytest.mark.parametrize(
    "text,lang",
    [(EN, "en"), (UR_LATN, "ur-Latn"), (UR, "ur")],
)
def test_every_attack_changes_text_and_is_deterministic(text, lang):
    for name, atk in ATTACKS.items():
        if lang not in atk.languages:
            continue
        p = perturb(text, name, "item-1")
        assert p != text, name
        assert p == perturb(text, name, "item-1"), name


@pytest.mark.parametrize(
    "name,text",
    [
        ("leet", EN),
        ("zero_width", EN),
        ("zero_width", UR),
        ("emoji_sub", EN),
        ("homoglyph", EN),
        ("translit_variant", UR_LATN),
        ("urdu_presentation", UR),
        ("repeat_chars", UR_LATN),
        ("star_mask", UR_LATN),
    ],
)
def test_normaliser_undoes_these_attacks(name, text):
    assert normalize(perturb(text, name, "k")) == normalize(text)


def test_attack_shapes():
    assert "*" in perturb(EN, "star_mask", "k")
    assert " " in perturb("abcdefgh", "spacing", "k")
    assert any(c * 3 in perturb(EN, "repeat_chars", "k") for c in "aeiou")
    assert any("؀" <= c <= "ۿ" for c in perturb(UR_LATN, "script_mix", "k"))


def test_random_attack_uses_language_attacks():
    rng = random.Random(0)
    outs = {random_attack(UR, "ur", rng) for _ in range(20)}
    assert all(any("؀" <= c <= "﻿" for c in o) for o in outs)
    assert random_attack("x", "xx", rng) == "x"


def _rec(i, lang, label, text):
    return Record(id=f"d:{i}", dataset="d", text=text, language=lang, label=label, split="test")


def test_sample_balanced_round_robins_cells():
    recs = [_rec(i, "en", "hate", "an idiot") for i in range(30)]
    recs += [_rec(100 + i, "ur", "neutral", UR) for i in range(3)]
    s = sample_balanced(recs, n=10)
    assert len(s) == 10
    assert sum(r.language == "ur" for r in s) == 3  # the small cell is used up, then the rest
    assert [r.id for r in s] == [r.id for r in sample_balanced(recs, n=10)]


def test_robustness_metrics_measures_drop():
    items = [_rec(i, "en", "hate", "an idiot here") for i in range(4)]
    items += [_rec(10 + i, "en", "neutral", "a lovely morning") for i in range(4)]

    def predict(texts):  # only the exact word "idiot" is caught
        return ["hate" if "idiot" in t else "neutral" for t in texts]

    m = robustness_metrics(items, predict)
    zw = m["attacks"]["zero_width"]
    assert zw["n"] == 8 and zw["acc_original"] == 1.0 and zw["acc_perturbed"] == 0.5
    assert zw["drop_points"] == 50.0
    assert m["attacks"]["urdu_presentation"] == {"n": 0}
    assert m["max_drop_points"] >= 50.0 and m["passed"] is False
    assert len(m["suite_sha256"]) == 64
