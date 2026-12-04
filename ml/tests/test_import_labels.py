from moderation_ml.label.import_labels import merge_annotations

A = [
    {"id": "own:1", "text": "t1", "language": "ur-Latn", "label": "hate",
     "target_groups": "religion", "uncertain": "0"},
    {"id": "own:2", "text": "t2", "language": "en", "label": "neutral", "target_groups": "",
     "uncertain": "0"},
]  # fmt: skip
B = [
    {"id": "own:1", "text": "t1", "language": "ur-Latn", "label": "hate",
     "target_groups": "religion", "uncertain": "0"},
    {"id": "own:2", "text": "t2", "language": "en", "label": "offensive", "target_groups": "",
     "uncertain": "0"},
]  # fmt: skip
ADJ = [{"id": "own:2", "label": "offensive", "target_groups": ""}]


def test_merge_uses_adjudication_on_disagreement():
    recs = {r.id: r for r in merge_annotations(A, B, ADJ)}
    assert recs["own:1"].label == "hate" and recs["own:1"].target_groups == ["religion"]
    assert recs["own:2"].label == "offensive"


def test_merge_drops_unresolved():
    assert [r.id for r in merge_annotations(A, B, [])] == ["own:1"]
