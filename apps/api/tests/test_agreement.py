import pytest

from moderation_api.ids import new_id
from moderation_api.services.agreement import cohen_kappa, selected_for_second_review


def test_kappa_textbook_example():
    # po = 0.75, pe = 0.5*0.25 + 0.5*0.75 = 0.5 -> kappa = 0.5
    assert cohen_kappa(["h", "h", "n", "n"], ["h", "n", "n", "n"]) == pytest.approx(0.5)


def test_kappa_edges():
    assert cohen_kappa([], []) is None
    assert cohen_kappa(["hate", "hate"], ["hate", "hate"]) == 1.0
    assert cohen_kappa(["hate"], ["neutral"]) == 0.0
    with pytest.raises(ValueError):
        cohen_kappa(["a"], [])


def test_second_review_selection_is_deterministic_and_about_one_in_ten():
    ids = [new_id("rev") for _ in range(5000)]
    picked = [selected_for_second_review(i) for i in ids]
    assert picked == [selected_for_second_review(i) for i in ids]
    assert 0.08 < sum(picked) / len(ids) < 0.12
