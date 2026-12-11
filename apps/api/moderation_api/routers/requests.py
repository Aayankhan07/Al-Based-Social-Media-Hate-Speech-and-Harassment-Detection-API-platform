from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.db.models import RequestRecord
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.schemas.common import ExplanationOut
from moderation_api.schemas.requests import ExplanationStatus
from moderation_api.services.audit import write_audit
from moderation_api.services.retention import scrub_request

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


# DECISION: deletion uses the key but not the rate limit (like explanation polling). It keeps
# the decision, scores and input_hash (spec 13: the hash is kept indefinitely) and clears the
# text, blob, client context and explanation. A pending review item stays; the reviewer sees
# "input not stored" (ExplanationOut accepts the {"method": "deleted"} shape, so the queue works).
@router.delete("/{request_id}", status_code=204)
def delete_inputs(
    request_id: str,
    key: ApiKeyContext = Depends(require_api_key),
    db: Session = Depends(get_db),
) -> Response:
    row = db.get(RequestRecord, request_id)
    if row is None or row.api_key_id != key.id:
        raise ApiError(404, "not_found", "request_id not found for this key")
    scrub_request(db, row)
    write_audit(db, actor_id=f"key:{key.id}", action="request.inputs_deleted", subject=row.id)
    db.commit()
    return Response(status_code=204)
