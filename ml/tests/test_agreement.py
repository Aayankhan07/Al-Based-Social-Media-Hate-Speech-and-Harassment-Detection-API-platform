from moderation_ml.label.agreement import cohen_kappa, per_label_kappa


def test_kappa_perfect_and_chance():
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    assert abs(cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])) < 1e-9


def test_per_label():
    k = per_label_kappa(
        ["hate", "neutral", "hate"], ["hate", "neutral", "neutral"], ["hate", "neutral"]
    )
    assert set(k) == {"hate", "neutral"} and 0 <= k["hate"] <= 1
