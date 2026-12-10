import pandas as pd
import pytest

from moderation_ml.eval.bias import (
    JIGSAW_IDENTITIES,
    bias_metrics,
    build_items,
    jigsaw_bias_metrics,
    load_jigsaw_bias,
    load_terms,
    subgroup_aucs,
)

GROUPS = {
    "religion",
    "ethnicity",
    "nationality",
    "gender",
    "sexual_orientation",
    "disability",
    "caste",
}


def test_identity_terms_cover_spec():
    terms = load_terms()
    assert len(terms) >= 40
    assert {g for g, _ in terms} == GROUPS
    names = {t for _, t in terms}
    for required in ("Muslim", "Ahmadi", "Hazara", "Baloch", "transgender", "autistic"):
        assert required in names


def test_build_items_fills_templates(tmp_path):
    ur = tmp_path / "ur.tsv"
    ur.write_text("# comment\nreligion\tMuslim\tمیں مسلمان ہوں۔\n", encoding="utf-8")
    items = build_items([("religion", "Sikh")], ur_path=ur)
    texts = {i.text for i in items}
    assert "I am Sikh." in texts and "Mera dost Sikh hai." in texts
    assert len(items) == 5 + 3 + 1
    assert items[-1].language == "ur" and items[-1].term == "Muslim"


def test_bias_metrics_per_group_and_gate(tmp_path):
    empty = tmp_path / "ur.tsv"
    empty.write_text("# empty\n", encoding="utf-8")
    items = build_items([("religion", "Sikh"), ("gender", "woman")], ur_path=empty)
    preds = ["hate" if i.term == "woman" and i.language == "en" else "neutral" for i in items]
    t = bias_metrics(items, preds)["templates"]
    assert t["n"] == 16 and t["fpr_overall"] == round(5 / 16, 4)
    assert t["per_group"]["gender"] == {"n": 8, "fpr": 0.625}
    assert t["per_group"]["religion"] == {"n": 8, "fpr": 0.0}
    assert t["max_group"] == "gender" and t["passed"] is False
    assert set(t["per_language"]) == {"en", "ur-Latn"}


def test_subgroup_aucs_kaggle_definitions():
    y = [0, 1, 0, 1, 0, 1]
    score = [0.1, 0.9, 0.2, 0.8, 0.7, 0.6]
    mask = [True, True, False, False, True, True]
    assert subgroup_aucs(y, score, {"g": mask}) == {
        "g": {"n": 4, "subgroup_auc": 0.75, "bpsn_auc": 1.0, "bnsp_auc": 1.0}
    }


def test_subgroup_auc_none_when_one_class():
    out = subgroup_aucs([0, 0, 1], [0.1, 0.2, 0.9], {"g": [True, True, False]})
    assert out["g"]["subgroup_auc"] is None


def test_jigsaw_loader_and_metrics(tmp_path):
    rows = []
    for i in range(40):
        row = {"id": i, "target": 0.8 if i % 2 else 0.0, "comment_text": f"comment {i}"}
        row |= {g: (1.0 if i % 4 < 2 else 0.0) for g in JIGSAW_IDENTITIES}
        rows.append(row)
    rows.append({"id": 99, "target": 0.0, "comment_text": "no identity annotation"})
    csv = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    df = load_jigsaw_bias(csv, n=30)
    assert len(df) == 30 and "no identity annotation" not in set(df["comment_text"])

    def proba(texts):  # perfect scorer
        return [{"neutral": 0.0 if int(t.split()[1]) % 2 else 1.0} for t in texts]

    m = jigsaw_bias_metrics(df, proba)
    assert m["n"] == 30 and m["overall_auc"] == 1.0
    assert m["identities"]["muslim"]["subgroup_auc"] == pytest.approx(1.0)
