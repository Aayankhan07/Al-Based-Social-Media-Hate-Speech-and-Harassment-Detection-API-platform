from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.db.models import RequestRecord
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.schemas.common import ExplanationOut
from moderation_api.schemas.requests import ExplanationStatus

router = APIRouter(prefix="/v1/requests")

_STATUS = {"pending": "pending", "failed": "failed"}


# DECISION: polling uses the key but not the rate limit, so waiting for spans does not use up
# the caller's moderation quota.
@router.get("/{request_id}/explanation", response_model=ExplanationStatus)
def get_explanation(
    request_id: str,
    key: ApiKeyContext = Depends(require_api_key),
    db: Session = Depends(get_db),
) -> ExplanationStatus:
    row = db.get(RequestRecord, request_id)
    if row is None or row.api_key_id != key.id:
        raise ApiError(404, "not_found", "request_id not found for this key")
    expl = ExplanationOut(**row.explanation)
    return ExplanationStatus(
        request_id=row.id,
        model_version=row.model_version,
        status=_STATUS.get(expl.method, "ready"),
        explanation=expl,
    )
