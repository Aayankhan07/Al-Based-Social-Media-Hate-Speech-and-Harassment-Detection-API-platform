import csv
import json

from moderation_ml.label.export_for_labelling import COLUMNS, export


def test_export_writes_identical_sheets(tmp_path):
    cand = tmp_path / "candidates.jsonl"
    rows = [{"id": "own:0", "text": "yeh kya hai bhai"}, {"id": "own:1", "text": "nice video"}]
    cand.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    a, b = export(cand, tmp_path)
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")
    with open(a, encoding="utf-8") as f:
        out = list(csv.DictReader(f))
    assert list(out[0]) == list(COLUMNS)
    assert [r["language"] for r in out] == ["ur-Latn", "en"]
    assert all(r["label"] == "" for r in out)
