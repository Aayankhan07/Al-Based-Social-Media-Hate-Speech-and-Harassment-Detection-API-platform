from datetime import UTC, date, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.db.models import UsageDaily
from moderation_api.db.session import get_db
from moderation_api.detectors.base import LABELS
from moderation_api.schemas.usage import UsageDay, UsageResponse
from moderation_api.services.usage import as_date, usage_rows, watermark

router = APIRouter(prefix="/v1")


def _rows(db: Session, key_id: str, from_: date, to: date) -> list[tuple[date, str, str, int]]:
    """Days up to the usage_daily watermark from the table; later days live from requests."""
    mark = watermark(db)
    rows: list[tuple[date, str, str, int]] = []
    if mark is not None and from_ <= mark:
        stored = (
            db.query(UsageDaily.date, UsageDaily.endpoint, UsageDaily.label, UsageDaily.count)
            .filter(UsageDaily.api_key_id == key_id)
            .filter(UsageDaily.date >= from_, UsageDaily.date <= min(to, mark))
            .all()
        )
        rows += [(as_date(d), e, lbl, n) for d, e, lbl, n in stored]
    live_from = max(from_, mark + timedelta(days=1)) if mark is not None else from_
    if live_from <= to:
        rows += [(d, e, lbl, n) for d, _k, e, lbl, n in usage_rows(db, live_from, to, key_id)]
    return rows


@router.get("/usage", response_model=UsageResponse, response_model_by_alias=True)
def usage(
    key: ApiKeyContext = Depends(require_api_key),
    db: Session = Depends(get_db),
    from_: date | None = Query(default=None, alias="from"),
    to: date | None = None,
) -> UsageResponse:
    to = to or datetime.now(UTC).date()
    from_ = from_ or (to - timedelta(days=30))
    days: dict[str, UsageDay] = {}
    for d, endpoint, label, n in _rows(db, key.id, from_, to):
        u = days.setdefault(
            d.isoformat(),
            UsageDay(
                date=d.isoformat(),
                requests=0,
                by_endpoint={},
                by_label={lbl: 0 for lbl in LABELS},
            ),
        )
        u.requests += n
        u.by_endpoint[endpoint] = u.by_endpoint.get(endpoint, 0) + n
        u.by_label[label] = u.by_label.get(label, 0) + n
    return UsageResponse(
        key_prefix=key.prefix,
        **{"from": from_.isoformat()},
        to=to.isoformat(),
        days=sorted(days.values(), key=lambda x: x.date),
        total=sum(u.requests for u in days.values()),
    )
