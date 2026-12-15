from datetime import UTC, date, datetime

import pytest
from sqlalchemy import select, text
from sqlalchemy.dialects import postgresql

from moderation_api.cli import main
from moderation_api.db.models import UsageDaily
from moderation_api.services.usage import (
    _day,
    materialise_day,
    pending_days,
    redo_day,
    rollup,
    usage_rows,
    watermark,
)
from tests.conftest import TEST_DB
from tests.helpers_ops import ops_request


def _at(d: int, h: int = 10) -> datetime:
    return datetime(2026, 12, d, h, tzinfo=UTC)


def _seed(db):
    db.add(ops_request("req_a", label="hate", created_at=_at(7)))
    db.add(ops_request("req_b", label="hate", created_at=_at(7, 23)))
    db.add(ops_request("req_c", label="neutral", endpoint="image", created_at=_at(7)))
    db.add(ops_request("req_d", label="neutral", created_at=_at(8)))
    db.commit()


def _rows(db, day):
    rows = db.query(UsageDaily).filter(UsageDaily.date == day).all()
    return sorted((r.api_key_id, r.endpoint, r.label, r.count) for r in rows)


def test_materialise_day_counts_one_day_and_is_idempotent(db, api_key):
    _seed(db)
    assert materialise_day(db, date(2026, 12, 7)) == 2
    expected = [("key_test", "image", "neutral", 1), ("key_test", "text", "hate", 2)]
    assert _rows(db, date(2026, 12, 7)) == expected
    materialise_day(db, date(2026, 12, 7))
    assert _rows(db, date(2026, 12, 7)) == expected
    assert _rows(db, date(2026, 12, 8)) == []


def test_pending_days_and_rollup(db, api_key):
    assert pending_days(db, date(2026, 12, 10)) == []  # no requests at all
    _seed(db)
    assert pending_days(db, date(2026, 12, 10)) == [date(2026, 12, d) for d in (7, 8, 9)]
    assert rollup(db, date(2026, 12, 10)) == [date(2026, 12, d) for d in (7, 8, 9)]
    assert watermark(db) == date(2026, 12, 8)  # the 9th had no traffic, so no rows
    assert pending_days(db, date(2026, 12, 10)) == [date(2026, 12, 9)]
    assert pending_days(db, date(2026, 12, 9)) == []


def test_redo_day_refuses_today_and_future(db, api_key):
    _seed(db)
    for bad in (date(2026, 12, 10), date(2026, 12, 11)):
        with pytest.raises(ValueError, match="before today"):
            redo_day(db, bad, today=date(2026, 12, 10))
    assert watermark(db) is None  # nothing written


def test_redo_day_after_watermark_fills_the_gap_first(db, api_key):
    _seed(db)
    db.add(ops_request("req_e", label="hate", created_at=_at(9)))
    db.commit()
    today = date(2026, 12, 11)
    # No watermark yet: redoing the 9th must also materialise the 7th and 8th.
    assert redo_day(db, date(2026, 12, 9), today) == [date(2026, 12, d) for d in (7, 8, 9)]
    assert _rows(db, date(2026, 12, 7)) != []
    assert _rows(db, date(2026, 12, 8)) == [("key_test", "text", "neutral", 1)]
    assert _rows(db, date(2026, 12, 9)) == [("key_test", "text", "hate", 1)]
    assert watermark(db) == date(2026, 12, 9)


def test_redo_day_at_or_below_watermark_only_redoes_that_day(db, api_key):
    _seed(db)
    rollup(db, date(2026, 12, 10))
    assert redo_day(db, date(2026, 12, 7), date(2026, 12, 10)) == [date(2026, 12, 7)]


def test_cli_rollup(app, db, api_key, capsys, monkeypatch):
    _seed(db)
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["rollup-usage", "--date", "2026-12-08"])
    # The 7th was pending below the watermark-to-be, so it is materialised first.
    assert _rows(db, date(2026, 12, 7)) != []
    assert _rows(db, date(2026, 12, 8)) == [("key_test", "text", "neutral", 1)]
    assert "2026-12-08" in capsys.readouterr().out


def test_cli_rollup_refuses_today(app, db, api_key, monkeypatch):
    _seed(db)
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    today = datetime.now(UTC).date().isoformat()
    with pytest.raises(SystemExit):
        main(["rollup-usage", "--date", today])
    assert watermark(db) is None


def test_cli_rollup_all_pending(app, db, api_key, capsys, monkeypatch):
    _seed(db)
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["rollup-usage"])
    assert "2026-12-07" in capsys.readouterr().out
    assert watermark(db) is not None


def test_day_boundaries_are_utc_half_open(db, api_key):
    edge = datetime(2026, 12, 7, 23, 59, 59, 999999, tzinfo=UTC)
    db.add(ops_request("req_e1", created_at=edge))
    db.add(ops_request("req_e2", created_at=datetime(2026, 12, 8, 0, 0, 0, tzinfo=UTC)))
    db.commit()
    got = {(d, n) for d, _, _, _, n in usage_rows(db, date(2026, 12, 7), date(2026, 12, 8))}
    assert got == {(date(2026, 12, 7), 1), (date(2026, 12, 8), 1)}
    assert [d for d, *_ in usage_rows(db, date(2026, 12, 7), date(2026, 12, 7))] == [
        date(2026, 12, 7)
    ]
    assert pending_days(db, date(2026, 12, 9)) == [date(2026, 12, 7), date(2026, 12, 8)]


def test_postgres_sql_converts_to_utc_and_keeps_bare_column_filter():
    sql = str(
        select(_day("postgresql"))
        .where(_day("postgresql") == date(2026, 12, 7))
        .compile(dialect=postgresql.dialect())
    )
    assert "timezone(" in sql and "date(" in sql
    assert "timezone(" not in str(select(_day("sqlite")))


@pytest.mark.skipif(not TEST_DB.startswith("postgresql"), reason="needs Postgres (CI)")
def test_postgres_counts_utc_day_whatever_the_session_time_zone(db, api_key):
    # 20:00Z is already the next day in Asia/Karachi (UTC+5).
    db.add(ops_request("req_tz", created_at=datetime(2026, 12, 7, 20, tzinfo=UTC)))
    db.commit()
    db.execute(text("SET LOCAL TIME ZONE 'Asia/Karachi'"))  # reset at the transaction's end
    assert [(d, n) for d, _, _, _, n in usage_rows(db, date(2026, 12, 7), date(2026, 12, 8))] == [
        (date(2026, 12, 7), 1)
    ]
    db.rollback()
