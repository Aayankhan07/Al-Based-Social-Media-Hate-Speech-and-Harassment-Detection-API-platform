"""Human review queue (spec 09): first decisions, blind second reviews, agreement, counters."""

from datetime import UTC, datetime

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from moderation_api.db.models import Feedback, ModelVersion, RequestRecord, ReviewItem, User
from moderation_api.errors import ApiError
from moderation_api.schemas.common import Decision, ExplanationOut
from moderation_api.schemas.review import FeedbackOut, ReviewItemOut, ReviewStats
from moderation_api.services.agreement import cohen_kappa, selected_for_second_review
from moderation_api.services.audit import write_audit
from moderation_api.services.image_match import forget_file, remember

DECIDED = ("agreed", "overturned")
RETRAIN_THRESHOLD = 300


def _iso(dt: datetime | None) -> str | None:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


def awaiting_second(user_id: str | None = None):
    """Decided items picked for a second review that nobody has second-reviewed yet."""
    cond = [
        ReviewItem.needs_second_review.is_(True),
        ReviewItem.second_label.is_(None),
        ReviewItem.status.in_(DECIDED),
    ]
    if user_id is not None:
        cond.append(ReviewItem.reviewer_id != user_id)
    return and_(*cond)


def queue(db: Session, user: User, limit: int) -> list[ReviewItem]:
    """Second reviews first (they finish the agreement sample), then pending items, oldest first."""
    second = list(
        db.scalars(
            select(ReviewItem)
            .where(awaiting_second(user.id))
            .order_by(ReviewItem.reviewed_at, ReviewItem.id)
            .limit(limit)
        )
    )
    if len(second) >= limit:
        return second
    first = db.scalars(
        select(ReviewItem)
        .where(ReviewItem.status == "pending")
        .order_by(ReviewItem.created_at, ReviewItem.id)
        .limit(limit - len(second))
    )
    return [*second, *first]


def item_out(db: Session, item: ReviewItem) -> ReviewItemOut:
    req = db.get(RequestRecord, item.request_id)
    fb = db.scalars(
        select(Feedback)
        .where(Feedback.request_id == req.id)
        .order_by(Feedback.created_at.desc(), Feedback.id.desc())
    ).first()
    return ReviewItemOut(
        id=item.id,
        request_id=req.id,
        reason=item.reason,
        # DECISION: second-stage items report status "pending" so the blind second
        # reviewer cannot infer the first reviewer's agree/overturn choice.
        status="pending" if item.status in DECIDED else item.status,
        stage="first" if item.status == "pending" else "second",
        created_at=_iso(item.created_at),
        endpoint=req.endpoint,
        model_version=req.model_version,
        language_detected=req.language_detected,
        input_text=req.input_text,
        decision=Decision(
            label=req.label,
            scores=req.scores,
            confidence=req.confidence,
            target_groups=req.target_groups,
            policy_category=req.policy_category,
            severity=req.severity,
            recommended_action=req.recommended_action,
            needs_review=req.needs_review,
        ),
        explanation=ExplanationOut(**req.explanation),
        feedback=FeedbackOut(
            correct_label=fb.correct_label,
            correct_target_groups=fb.correct_target_groups,
            note=fb.note,
        )
        if fb
        else None,
    )


def decide(
    db: Session,
    item_id: str,
    user: User,
    action: str,
    label: str | None = None,
    target_groups: list[str] | None = None,
    note: str | None = None,
) -> tuple[ReviewItem, str]:
    item = db.get(ReviewItem, item_id)
    if item is None:
        raise ApiError(404, "not_found", "review item not found")
    if action == "overturn" and label is None:
        raise ApiError(400, "validation_error", "overturn needs a label")
    req = db.get(RequestRecord, item.request_id)
    chosen = label if action == "overturn" else req.label
    # DECISION: target groups only accompany hate (spec 02, changed in Phase 2).
    if chosen != "hate":
        targets: list[str] = []
    elif action == "overturn":
        targets = list(target_groups or [])
    else:
        targets = list(req.target_groups)
    if item.status == "pending":
        stage = "first"
        item.reviewer_id, item.reviewer_note, item.reviewed_at = user.id, note, datetime.now(UTC)
        if action == "skip":
            item.status = "skipped"
        else:
            item.status = "agreed" if action == "agree" else "overturned"
            item.final_label, item.final_target_groups = chosen, targets
            item.needs_second_review = selected_for_second_review(item.id)
            remember(db, req, chosen, targets)
    elif (
        item.needs_second_review
        and item.second_label is None
        and item.status in DECIDED
        and item.reviewer_id != user.id
    ):
        stage = "second"
        if action == "skip":
            # DECISION: a skipped second review leaves the agreement sample.
            item.needs_second_review = False
        else:
            item.second_label, item.second_reviewer_id = chosen, user.id
            if chosen != item.final_label:
                # Two people disagree: not certain enough to reuse.
                if req.endpoint == "image":
                    forget_file(db, req.input_hash)
    else:
        raise ApiError(409, "conflict", "this item has already been reviewed")
    write_audit(
        db,
        actor_id=user.id,
        action="review.decided",
        subject=item.id,
        detail={
            "stage": stage,
            "action": action,
            "label": None if action == "skip" else chosen,
            "target_groups": [] if action == "skip" else targets,
        },
    )
    db.commit()
    return item, stage


def stats(db: Session) -> ReviewStats:
    counts = dict(
        db.execute(select(ReviewItem.status, func.count()).group_by(ReviewItem.status)).all()
    )
    awaiting = db.scalar(select(func.count()).select_from(ReviewItem).where(awaiting_second()))
    pairs = db.execute(
        select(ReviewItem.final_label, ReviewItem.second_label).where(
            ReviewItem.second_label.is_not(None), ReviewItem.final_label.is_not(None)
        )
    ).all()
    kappa = cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])
    # DECISION: "new reviewed items" = exportable text items reviewed after the newest
    # registered text model (spec 09 trigger for retraining).
    last_model = db.scalar(
        select(func.max(ModelVersion.created_at)).where(ModelVersion.detector == "text")
    )
    q = (
        select(func.count())
        .select_from(ReviewItem)
        .join(RequestRecord, RequestRecord.id == ReviewItem.request_id)
        .where(
            ReviewItem.status.in_(DECIDED),
            RequestRecord.endpoint == "text",
            RequestRecord.input_text.is_not(None),
            # the same languages export_review keeps
            RequestRecord.language_detected.in_(("en", "ur", "ur-Latn")),
        )
    )
    if last_model is not None:
        q = q.where(ReviewItem.reviewed_at > last_model)
    return ReviewStats(
        pending=counts.get("pending", 0),
        awaiting_second=awaiting or 0,
        agreed=counts.get("agreed", 0),
        overturned=counts.get("overturned", 0),
        skipped=counts.get("skipped", 0),
        reviewed_since_last_model=db.scalar(q) or 0,
        retrain_threshold=RETRAIN_THRESHOLD,
        kappa=None if kappa is None else round(kappa, 4),
        kappa_n=len(pairs),
    )
