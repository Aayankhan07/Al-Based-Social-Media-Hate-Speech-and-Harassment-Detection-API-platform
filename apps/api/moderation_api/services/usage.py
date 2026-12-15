"""Daily usage per key (spec 03 `usage_daily`): live aggregation and nightly materialisation."""

from datetime import date, timedelta

from sqlalchemy import Date, delete, func
from sqlalchemy.orm import Session

from moderation_api.db.models import RequestRecord, UsageDaily


def as_date(v) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v)[:10])


def _day():
    # Typed as Date so bounds bind as DATE on Postgres (psycopg 3 does not cast VARCHAR).
    return func.date(RequestRecord.created_at, type_=Date)


def usage_rows(
    db: Session, start: date, end: date, api_key_id: str | None = None
) -> list[tuple[date, str, str, str, int]]:
    day = _day()
    q = db.query(
        day, RequestRecord.api_key_id, RequestRecord.endpoint, RequestRecord.label, func.count()
    )
    if api_key_id is not None:
        q = q.filter(RequestRecord.api_key_id == api_key_id)
    q = q.filter(day >= start, day <= end).group_by(
        day, RequestRecord.api_key_id, RequestRecord.endpoint, RequestRecord.label
    )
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
        first = db.query(func.min(_day())).scalar()
        if first is None:
            return []
        start = as_date(first)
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
