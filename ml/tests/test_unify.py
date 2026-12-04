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


def test_ruhsold_mapping(tmp_path):
    from datasets import ClassLabel, Dataset, DatasetDict, Features, Value

    from moderation_ml.data.unify import unify_ruhsold

    names = ["Abusive/Offensive", "Normal", "Religious Hate", "Sexism", "Profane/Untargeted"]
    feats = Features({"tweet": Value("string"), "label": ClassLabel(names=names)})
    rows = {"tweet": ["a b", "c d", "e f", "g h", "i j"], "label": [0, 1, 2, 3, 4]}
    DatasetDict(
        train=Dataset.from_dict(rows, features=feats),
        test=Dataset.from_dict({"tweet": ["k l"], "label": [1]}, features=feats),
        validation=Dataset.from_dict(rows, features=feats),
    ).save_to_disk(str(tmp_path))
    recs = unify_ruhsold(tmp_path)
    by_text = {r.text: r for r in recs}
    assert len(recs) == 6  # validation is skipped: in the source it repeats train
    assert all(r.language == "ur-Latn" for r in recs)
    assert (by_text["a b"].label, by_text["a b"].target_groups) == ("offensive", [])
    assert by_text["c d"].label == "neutral"
    assert (by_text["e f"].label, by_text["e f"].target_groups) == ("hate", ["religion"])
    assert (by_text["g h"].label, by_text["g h"].target_groups) == ("hate", ["gender"])
    assert by_text["i j"].label == "offensive"
    assert by_text["k l"].split == "test" and by_text["a b"].split == "unsplit"


def test_ruhsold_skips_unlabelled_rows(tmp_path):
    from datasets import ClassLabel, Dataset, DatasetDict, Features, Value

    from moderation_ml.data.unify import unify_ruhsold

    feats = Features({"tweet": Value("string"), "label": ClassLabel(names=["Normal"])})
    DatasetDict(
        train=Dataset.from_dict({"tweet": ["a"], "label": [0]}, features=feats),
        test=Dataset.from_dict({"tweet": ["b"], "label": [None]}, features=feats),
    ).save_to_disk(str(tmp_path))
    assert [r.text for r in unify_ruhsold(tmp_path)] == ["a"]


def test_urdu_abusive_mapping(tmp_path):
    import pandas as pd

    from moderation_ml.data.unify import unify_urdu_abusive

    (tmp_path).mkdir(exist_ok=True)
    # The source file is Excel despite its .csv name.
    pd.DataFrame(
        {"comment_class": [True, False], "comment_text": [" گالی والا جملہ ", "اچھا دن"]}
    ).to_excel(tmp_path / "Urdu Abusive Dataset.csv", index=False, engine="openpyxl")
    recs = unify_urdu_abusive(tmp_path)
    assert [(r.label, r.language, r.text) for r in recs] == [
        ("offensive", "ur", "گالی والا جملہ"),
        ("neutral", "ur", "اچھا دن"),
    ]


def test_hs_urdu_mapping(tmp_path):
    import pandas as pd

    from moderation_ml.data.unify import unify_hs_urdu

    pd.DataFrame({"Text": ["الف", "ب", "ج", None], "Label": ["h", "o", "n", "n"]}).to_excel(
        tmp_path / "HS Urdu.xlsx", index=False, engine="openpyxl"
    )
    recs = unify_hs_urdu(tmp_path)
    assert [(r.label, r.language) for r in recs] == [
        ("hate", "ur"),
        ("offensive", "ur"),
        ("neutral", "ur"),
    ]
