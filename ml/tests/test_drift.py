import csv
import json
from datetime import UTC, datetime, timedelta

import pytest
from moderation_api.db.base import Base
from moderation_api.db.models import MetricsHistory, ModelVersion, RequestRecord
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from moderation_ml.eval.drift import (
    DriftItem,
    history_table,
    main,
    read_labelled,
    record_score,
    sample_requests,
    score_pairs,
    write_sample,
)

NOW = datetime(2026, 12, 17, 12, tzinfo=UTC)


def _req(rid, *, label="hate", text="t", version="v1", endpoint="text", age_days=1):
    return RequestRecord(
        id=rid,
        api_key_id="key_x",
        endpoint=endpoint,
        model_version=version,
        language_requested="auto",
        language_detected="en",
        label=label,
        scores={},
        confidence=0.9,
        target_groups=[],
        policy_category="p",
        severity="s",
        recommended_action="a",
        needs_review=False,
        explanation={},
        input_hash="h",
        input_text=text,
        latency_ms=1,
        created_at=NOW - timedelta(days=age_days),
    )


@pytest.fixture
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'd.sqlite').as_posix()}")
    Base.metadata.create_all(eng)
    with Session(eng) as db:
        db.add(
            ModelVersion(
                id="mv_1", detector="text", version="v1", artifact_uri="x", status="active"
            )
        )
        for i, label in enumerate(["hate", "neutral", "offensive", "neutral", "harassment"]):
            db.add(_req(f"req_{i}", label=label, text=f"text {i}"))
        db.add(_req("req_old", age_days=8))
        db.add(_req("req_notext", text=None))
        db.add(_req("req_img", endpoint="image"))
        db.add(_req("req_v0", version="v0"))
        db.commit()
    return eng


def test_sample_takes_recent_text_requests_of_the_active_version(engine):
    with Session(engine) as db:
        version, items = sample_requests(db, now=NOW, n=100)
        assert version == "v1"
        assert sorted(i.request_id for i in items) == [f"req_{i}" for i in range(5)]
        _, three = sample_requests(db, now=NOW, n=3)
        assert len(three) == 3
        assert sample_requests(db, now=NOW, n=3)[1] == three  # seeded by the date


def test_no_active_version_needs_override(engine):
    with Session(engine) as db:
        db.query(ModelVersion).delete()
        db.commit()
        with pytest.raises(LookupError):
            sample_requests(db, now=NOW)
        assert sample_requests(db, now=NOW, model_version="v0")[0] == "v0"


def _fill(out_dir, gold: dict):
    path = out_dir / "to_label.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert "model_label" not in rows[0]  # blind relabelling
    for r in rows:
        r["gold_label"] = gold[r["request_id"]]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_write_label_score_record(engine, tmp_path):
    out = tmp_path / "2026-12-17"
    with Session(engine) as db:
        version, items = sample_requests(db, now=NOW)
    write_sample(out, version=version, detector="text", sample_date=NOW.date(), items=items)
    gold = {
        "req_0": "hate",
        "req_1": "neutral",
        "req_2": "neutral",
        "req_3": "neutral",
        "req_4": "skip",
    }
    _fill(out, gold)
    meta, pairs = read_labelled(out)
    assert meta["model_version"] == "v1" and len(pairs) == 4
    scores = score_pairs(pairs)
    assert scores["n"] == 4 and scores["accuracy"] == 0.75
    with Session(engine) as db:
        record_score(db, meta=meta, scores=scores)
        record_score(db, meta=meta, scores=scores)  # re-recording replaces
        rows = db.query(MetricsHistory).all()
        assert len(rows) == 1 and rows[0].metric == "drift_macro_f1"
        assert rows[0].value == pytest.approx(scores["macro_f1"]) and rows[0].n == 4
        assert "| 2026-12-17 | v1 | 4 |" in history_table(db)


def test_unlabelled_rows_are_rejected(engine, tmp_path):
    out = tmp_path / "s"
    with Session(engine) as db:
        version, items = sample_requests(db, now=NOW)
    write_sample(out, version=version, detector="text", sample_date=NOW.date(), items=items)
    with pytest.raises(ValueError, match="gold_label"):
        read_labelled(out)


def test_cli_sample_and_history(engine, tmp_path, capsys):
    main(["sample", "--out-root", str(tmp_path), "--date", "2026-12-17"], engine=engine, now=NOW)
    assert (tmp_path / "2026-12-17" / "to_label.csv").exists()
    meta = json.loads((tmp_path / "2026-12-17" / "meta.json").read_text())
    assert meta["n"] == 5 and meta["sample_date"] == "2026-12-17"
    main(["history"], engine=engine)
    assert "drift_macro_f1" in capsys.readouterr().out


@pytest.fixture(autouse=True)
def _no_ambient_database(monkeypatch):
    # No test may reach a real database through the environment.
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_cli_without_engine_and_database_url_exits():
    with pytest.raises(SystemExit):
        main(["history"])


def test_sample_refuses_to_overwrite_labels_unless_forced(engine, tmp_path):
    args = ["sample", "--out-root", str(tmp_path), "--date", "2026-12-17"]
    main(args, engine=engine, now=NOW)
    csv_path = tmp_path / "2026-12-17" / "to_label.csv"
    csv_path.write_text("annotator work", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(args, engine=engine, now=NOW)
    assert csv_path.read_text(encoding="utf-8") == "annotator work"
    main([*args, "--force"], engine=engine, now=NOW)
    assert "request_id" in csv_path.read_text(encoding="utf-8-sig")


def test_seed_follows_the_sample_date_not_the_clock(engine):
    day = NOW.date()
    with Session(engine) as db:
        expected = sample_requests(db, now=NOW, n=2)[1]
        later = NOW + timedelta(hours=6)  # same window rows, different clock
        assert sample_requests(db, now=later, n=2, sample_date=day)[1] == expected
        # CLI: --date wins over the clock (the date differs from now's date here)
    other_now = NOW + timedelta(days=1)
    with Session(engine) as db:
        assert sample_requests(db, now=other_now, n=2, sample_date=day)[1] == expected


def test_cli_date_seeds_the_draw(engine, tmp_path):
    main(
        ["sample", "--out-root", str(tmp_path), "--date", "2026-12-17", "--n", "2"],
        engine=engine,
        now=NOW + timedelta(days=1),
    )
    ids = [
        json.loads(x)["request_id"]
        for x in (tmp_path / "2026-12-17" / "predictions.jsonl").read_text().splitlines()
    ]
    with Session(engine) as db:
        assert ids == [i.request_id for i in sample_requests(db, now=NOW, n=2)[1]]


def test_error_messages_carry_no_text_or_gold_value(engine, tmp_path):
    out = tmp_path / "s"
    with Session(engine) as db:
        version, items = sample_requests(db, now=NOW)
    write_sample(out, version=version, detector="text", sample_date=NOW.date(), items=items)
    _fill(out, {i.request_id: "secret-annotator-note" for i in items})
    with pytest.raises(ValueError) as exc:
        read_labelled(out)
    assert "secret-annotator-note" not in str(exc.value)
    assert "text 0" not in str(exc.value)


def test_engine_hides_bound_parameters(tmp_path, monkeypatch):
    from sqlalchemy import text
    from sqlalchemy.exc import IntegrityError

    from moderation_ml.eval.drift import _engine

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'e.sqlite').as_posix()}")
    eng = _engine()
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE t (id TEXT PRIMARY KEY)"))
        conn.execute(text("INSERT INTO t VALUES ('RAW-USER-TEXT')"))
    with pytest.raises(IntegrityError) as err, eng.begin() as conn:
        conn.execute(text("INSERT INTO t VALUES (:v)"), {"v": "RAW-USER-TEXT"})
    assert "RAW-USER-TEXT" not in str(err.value)


def test_empty_sample_writes_nothing_and_says_why(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'e.sqlite').as_posix()}")
    Base.metadata.create_all(eng)
    with Session(eng) as db:
        db.add(
            ModelVersion(
                id="mv_1", detector="text", version="v1", artifact_uri="x", status="active"
            )
        )
        db.commit()
    out_root = tmp_path / "drift"
    with pytest.raises(SystemExit, match="no text requests"):
        main(["sample", "--out-root", str(out_root), "--date", "2026-12-17"], engine=eng, now=NOW)
    assert not out_root.exists()


@pytest.mark.parametrize("lead", ["=", "+", "-", "@", "\t", "\r"])
def test_formula_cells_are_neutralised_in_to_label_csv(tmp_path, lead):
    out = tmp_path / "s"
    items = [
        DriftItem("req_1", "en", f"{lead}HYPERLINK(1)", "hate"),
        DriftItem("req_2", "en", "ok", "hate"),
    ]
    write_sample(out, version="v1", detector="text", sample_date=NOW.date(), items=items)
    with open(out / "to_label.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["text"] == f"'{lead}HYPERLINK(1)"
    assert rows[1]["text"] == "ok"
    # Scoring never reads the text column.
    for row in rows:
        row["text"] = "edited"
        row["gold_label"] = "hate"
    with open(out / "to_label.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _, pairs = read_labelled(out)
    assert len(pairs) == 2


def test_sample_stdout_has_none_of_the_sampled_text(engine, tmp_path, capsys):
    main(["sample", "--out-root", str(tmp_path), "--date", "2026-12-17"], engine=engine, now=NOW)
    captured = capsys.readouterr()
    for i in range(5):
        assert f"text {i}" not in captured.out + captured.err
