from sqlalchemy import create_engine, text

from moderation_ml.data import export_review as er
from moderation_ml.schema import Record, read_jsonl, write_jsonl


def _row(rid, txt, lang="en", status="agreed", label="neutral", targets=None):
    return {
        "request_id": rid,
        "input_text": txt,
        "language_detected": lang,
        "status": status,
        "final_label": label,
        "final_target_groups": targets,
    }


def test_rows_to_records():
    rows = [
        _row("req_1", "tum pagal ho", "ur-Latn", "overturned", "harassment", "[]"),
        _row("req_2", "hello there"),
        _row("req_3", "x", "und"),
        _row("req_4", "HELLO   there"),
        _row("req_5", "in the test set"),
        _row("req_6", "   "),
    ]
    recs, skipped = er.rows_to_records(rows, exclude_keys={"in the test set"})
    assert [r.id for r in recs] == ["review:req_1", "review:req_2"]
    assert recs[0].dataset == "review" and recs[0].split == "train"
    assert recs[0].source_label == "overturned" and recs[0].label == "harassment"
    assert skipped == {"language": 1, "empty": 1, "overlap": 1, "duplicate": 1}
    assert [er.record_weight(r) for r in recs] == [2.0, 1.0]
    other = Record(id="d:1", dataset="davidson", text="t", language="en", label="hate")
    assert er.record_weight(other) == 1.0


DDL = [
    "CREATE TABLE api_keys (id TEXT PRIMARY KEY, store_inputs BOOLEAN NOT NULL)",
    "CREATE TABLE requests (id TEXT PRIMARY KEY, api_key_id TEXT, endpoint TEXT, "
    "input_text TEXT, language_detected TEXT)",
    "CREATE TABLE review_items (id TEXT PRIMARY KEY, request_id TEXT, status TEXT, "
    "final_label TEXT, final_target_groups JSON, reviewed_at TIMESTAMP)",
    "INSERT INTO api_keys VALUES ('key_a', 1), ('key_b', 0)",
    "INSERT INTO requests VALUES ('req_1', 'key_a', 'text', 'they are vermin', 'en'), "
    "('req_2', 'key_b', 'text', 'private text', 'en'), "
    "('req_3', 'key_a', 'text', 'still pending', 'en'), "
    "('req_4', 'key_a', 'image', 'meme words', 'en')",
    "INSERT INTO review_items VALUES "
    "('rev_1', 'req_1', 'overturned', 'hate', '[\"ethnicity\"]', '2026-12-09 10:00:00'), "
    "('rev_2', 'req_2', 'agreed', 'neutral', '[]', '2026-12-09 10:00:00'), "
    "('rev_3', 'req_3', 'pending', NULL, NULL, NULL), "
    "('rev_4', 'req_4', 'agreed', 'hate', '[]', '2026-12-09 10:00:00')",
]


def test_export_is_incremental(tmp_path, monkeypatch, capsys):
    url = f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}"
    with create_engine(url).begin() as c:
        for stmt in DDL:
            c.execute(text(stmt))
    out, man = tmp_path / "processed", tmp_path / "manifests"
    write_jsonl(
        out / "davidson.jsonl",
        [
            Record(
                id="d:1",
                dataset="davidson",
                text="a dev text",
                language="en",
                label="hate",
                split="dev",
            )
        ],
    )
    monkeypatch.setenv("DATABASE_URL", url)
    er.main(["--out", str(out), "--manifests", str(man), "--date", "2026-12-10"])
    recs = read_jsonl(out / "review_2026-12-10.jsonl")
    assert [(r.id, r.label, r.target_groups) for r in recs] == [
        ("review:req_1", "hate", ["ethnicity"])
    ]
    assert (man / "review_2026-12-10.sha256").exists()
    capsys.readouterr()
    er.main(["--out", str(out), "--manifests", str(man), "--date", "2026-12-11"])
    assert "nothing new" in capsys.readouterr().out
    assert not (out / "review_2026-12-11.jsonl").exists()
