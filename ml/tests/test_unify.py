from pathlib import Path

from moderation_ml.data.unify import unify_davidson, unify_jigsaw_row

FIX = Path(__file__).parent / "fixtures"
_JIGSAW_COLS = ["identity_hate", "threat", "insult", "obscene", "toxic", "severe_toxic"]


def _row(**on):
    return {k: on.get(k, 0) for k in _JIGSAW_COLS}


def test_davidson_mapping():
    recs = unify_davidson(FIX / "davidson")
    labels = {r.id: r.label for r in recs}
    assert labels["davidson:0"] == "hate"  # class 0
    assert labels["davidson:1"] == "offensive"  # class 1
    assert labels["davidson:2"] == "neutral"  # class 2
    assert all(r.language == "en" for r in recs)


def test_jigsaw_mapping():
    assert unify_jigsaw_row(_row(identity_hate=1, toxic=1)) == "hate"
    assert unify_jigsaw_row(_row(threat=1, toxic=1)) == "harassment"
    assert unify_jigsaw_row(_row(obscene=1, toxic=1)) == "offensive"
    assert unify_jigsaw_row(_row()) == "neutral"
