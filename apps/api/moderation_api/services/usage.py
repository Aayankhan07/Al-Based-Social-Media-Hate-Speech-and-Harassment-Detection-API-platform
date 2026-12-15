"""Daily usage per key (spec 03 `usage_daily`): live aggregation and nightly materialisation."""

from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy import Date, delete, func
from sqlalchemy.orm import Session

from moderation_api.db.models import RequestRecord, UsageDaily


def as_date(v) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v)[:10])


def _day(dialect: str):
    """UTC calendar day of created_at, typed as Date so bounds bind as DATE on Postgres.

    On Postgres date(timestamptz) uses the session TimeZone, so convert to UTC explicitly.
    SQLite stores naive UTC, where plain date() is already right.
    """
    col = RequestRecord.created_at
    if dialect == "postgresql":
        return func.date(func.timezone("UTC", col), type_=Date)
    return func.date(col, type_=Date)


def _utc_start(d: date) -> datetime:
    return datetime.combine(d, time.min, tzinfo=UTC)


def usage_rows(
    db: Session, start: date, end: date, api_key_id: str | None = None
) -> list[tuple[date, str, str, str, int]]:
    day = _day(db.get_bind().dialect.name)
    q = db.query(
        day, RequestRecord.api_key_id, RequestRecord.endpoint, RequestRecord.label, func.count()
    )
    if api_key_id is not None:
        q = q.filter(RequestRecord.api_key_id == api_key_id)
    # Filter on the bare column (index-friendly) with half-open UTC bounds.
    q = q.filter(
        RequestRecord.created_at >= _utc_start(start),
        RequestRecord.created_at < _utc_start(end + timedelta(days=1)),
    ).group_by(day, RequestRecord.api_key_id, RequestRecord.endpoint, RequestRecord.label)
    return [(as_date(d), k, e, lbl, n) for d, k, e, lbl, n in q.all()]


def materialise_day(db: Session, day: date) -> int:
    rows = usage_rows(db, day, day)
    db.execute(delete(UsageDaily).where(UsageDaily.date == day))
    db.add_all(
        UsageDaily(api_key_id=k, date=d, endpoint=e, label=lbl, count=n) for d, k, e, lbl, n in rows
    )
    db.commit()
    return len(rows)


def watermark(db: Session) -> date | None:
    last = db.query(func.max(UsageDaily.date)).scalar()
    return as_date(last) if last is not None else None


def pending_days(db: Session, today: date) -> list[date]:
    """Days after the watermark up to yesterday; from the first request day when empty."""
    last = watermark(db)
    if last is not None:
        start = last + timedelta(days=1)
    else:
        first = db.query(func.min(RequestRecord.created_at)).scalar()
        if first is None:
            return []
        if first.tzinfo is None:  # SQLite returns naive UTC
            first = first.replace(tzinfo=UTC)
        start = first.astimezone(UTC).date()
    return [start + timedelta(days=i) for i in range((today - start).days)]


def rollup(db: Session, today: date) -> list[date]:
    days = pending_days(db, today)
    for d in days:
        materialise_day(db, d)
    return days


def redo_day(db: Session, day: date, today: date) -> list[date]:
    """Rematerialise one finished day without leaving gaps below the watermark.

    Readers trust every day up to the watermark (latest usage_daily.date), so a partial day
    (today or later) would freeze a wrong count, and a day past the watermark would leave
    the days between as zeros for ever. Hence: refuse day >= today, and when day is past the
    watermark first materialise the pending days before it. Returns the days written.
    """
    if day >= today:
        raise ValueError(f"can only redo days before today (UTC {today}); got {day}")
    days = pending_days(db, day)  # after the watermark, up to day - 1; empty if day <= watermark
    for d in days:
        materialise_day(db, d)
    materialise_day(db, day)
    return [*days, day]
