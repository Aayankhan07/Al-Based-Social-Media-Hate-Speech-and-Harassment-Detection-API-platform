from datetime import UTC, date, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy import Date, func
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.db.models import RequestRecord
from moderation_api.db.session import get_db
from moderation_api.detectors.base import LABELS
from moderation_api.schemas.usage import UsageDay, UsageResponse

router = APIRouter(prefix="/v1")


@router.get("/usage", response_model=UsageResponse, response_model_by_alias=True)
def usage(
    key: ApiKeyContext = Depends(require_api_key),
    db: Session = Depends(get_db),
    from_: date | None = Query(default=None, alias="from"),
    to: date | None = None,
) -> UsageResponse:
    to = to or datetime.now(UTC).date()
    from_ = from_ or (to - timedelta(days=30))
    # Typed as Date so the bounds bind as DATE on Postgres (psycopg 3 does not cast VARCHAR).
    day = func.date(RequestRecord.created_at, type_=Date)
    rows = (
        db.query(day, RequestRecord.endpoint, RequestRecord.label, func.count())
        .filter(RequestRecord.api_key_id == key.id)
        .filter(day >= from_, day <= to)
        .group_by(day, RequestRecord.endpoint, RequestRecord.label)
        .all()
    )
    days: dict[str, UsageDay] = {}
    for d, endpoint, label, n in rows:
        d = str(d)
        u = days.setdefault(
            d, UsageDay(date=d, requests=0, by_endpoint={}, by_label={lbl: 0 for lbl in LABELS})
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
