"""Stored-input lifecycle (spec 13): redaction, deletion on request, and the daily purge."""

from datetime import datetime, timedelta

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session

from moderation_api.db.models import RequestRecord, ReviewItem
from moderation_api.services.audit import write_audit
from moderation_api.services.image_match import forget_request
from moderation_api.services.review import DECIDED

# The explanation holds normalized_text and span texts, i.e. copies of the input.
DELETED_EXPLANATION = {"method": "deleted", "spans": [], "regions": [], "normalized_text": None}


def redact_explanation(expl: dict) -> dict:
    """Keep the method and offsets, drop every copy of the input text."""
    return {
        **expl,
        "normalized_text": None,
        "spans": [{**s, "text": ""} for s in expl.get("spans", [])],
    }


def scrub_request(db: Session, row: RequestRecord) -> None:
    row.input_text = None
    row.input_blob_uri = None
    row.context = None
    row.image_phash = None
    forget_request(db, row.id)
    row.explanation = dict(DELETED_EXPLANATION)
    # A reviewer can no longer see the text, so a still-missing second label must not be collected.
    db.execute(
        update(ReviewItem)
        .where(ReviewItem.request_id == row.id, ReviewItem.second_label.is_(None))
        .values(needs_second_review=False)
    )


def purge_inputs(
    db: Session, *, now: datetime, retention_days: int, actor_id: str = "system:purge"
) -> int:
    """Null inputs older than the retention window, except where a reviewer still needs them."""
    cutoff = now - timedelta(days=retention_days)
    # DECISION: "review items keep their text until reviewed, then follow the same rule" =
    # keep while pending or awaiting a second review, then for retention_days after review.
    still_open = or_(
        ReviewItem.status == "pending",
        and_(
            ReviewItem.needs_second_review.is_(True),
            ReviewItem.second_label.is_(None),
            ReviewItem.status.in_(DECIDED),
        ),
    )
    keep = select(ReviewItem.request_id).where(or_(still_open, ReviewItem.reviewed_at >= cutoff))
    result = db.execute(
        update(RequestRecord)
        .where(
            RequestRecord.created_at < cutoff,
            or_(RequestRecord.input_text.is_not(None), RequestRecord.input_blob_uri.is_not(None)),
            RequestRecord.id.not_in(keep),
        )
        .values(
            input_text=None,
            input_blob_uri=None,
            context=None,
            explanation=dict(DELETED_EXPLANATION),
        )
        .execution_options(synchronize_session=False)
    )
    count = result.rowcount or 0
    write_audit(
        db,
        actor_id=actor_id,
        action="inputs.purged",
        subject="requests",
        detail={"count": count, "retention_days": retention_days, "cutoff": cutoff.isoformat()},
    )
    db.commit()
    return count
