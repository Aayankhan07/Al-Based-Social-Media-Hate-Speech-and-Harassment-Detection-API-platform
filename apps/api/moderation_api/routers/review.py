from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from moderation_api.auth_console import require_reviewer
from moderation_api.db.models import User
from moderation_api.db.session import get_db
from moderation_api.schemas.review import (
    ReviewDecisionIn,
    ReviewDecisionOut,
    ReviewQueue,
    ReviewStats,
)
from moderation_api.services import review

router = APIRouter(prefix="/v1/review")


@router.get("/queue", response_model=ReviewQueue)
def get_queue(
    limit: int = Query(default=20, ge=1, le=50),
    user: User = Depends(require_reviewer),
    db: Session = Depends(get_db),
) -> ReviewQueue:
    return ReviewQueue(items=[review.item_out(db, it) for it in review.queue(db, user, limit)])


@router.post("/{item_id}/decision", response_model=ReviewDecisionOut)
def post_decision(
    item_id: str,
    body: ReviewDecisionIn,
    user: User = Depends(require_reviewer),
    db: Session = Depends(get_db),
) -> ReviewDecisionOut:
    item, stage = review.decide(
        db, item_id, user, body.action, body.label, body.target_groups, body.note
    )
    return ReviewDecisionOut(
        id=item.id,
        status=item.status,
        stage=stage,
        final_label=item.final_label,
        final_target_groups=item.final_target_groups,
        second_label=item.second_label,
    )


@router.get("/stats", response_model=ReviewStats)
def get_stats(
    _user: User = Depends(require_reviewer), db: Session = Depends(get_db)
) -> ReviewStats:
    return review.stats(db)
