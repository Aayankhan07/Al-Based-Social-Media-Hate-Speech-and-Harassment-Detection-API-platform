from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.db.models import Feedback, RequestRecord, ReviewItem
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.ids import new_id
from moderation_api.schemas.feedback import FeedbackRequest, FeedbackResponse

router = APIRouter(prefix="/v1")


@router.post("/feedback", response_model=FeedbackResponse, status_code=202)
def feedback(
    body: FeedbackRequest,
    key: ApiKeyContext = Depends(require_api_key),
    db: Session = Depends(get_db),
) -> FeedbackResponse:
    row = db.get(RequestRecord, body.request_id)
    if row is None or row.api_key_id != key.id:
        raise ApiError(404, "not_found", "request_id not found for this key")
    fb = Feedback(
        id=new_id("fb"),
        request_id=row.id,
        api_key_id=key.id,
        correct_label=body.correct_label,
        correct_target_groups=body.correct_target_groups,
        note=body.note,
    )
    db.add(fb)
    if db.query(ReviewItem).filter_by(request_id=row.id).one_or_none() is None:
        db.add(ReviewItem(id=new_id("rev"), request_id=row.id, reason="feedback"))
        row.needs_review = True
    db.commit()
    return FeedbackResponse(feedback_id=fb.id)
