import hashlib

from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext
from moderation_api.db.models import RequestRecord, ReviewItem
from moderation_api.detectors.base import DetectorOutput
from moderation_api.ids import new_id
from moderation_api.schemas.common import Decision
from moderation_api.services.retention import redact_explanation


def sample_hit(request_id: str, rate: float) -> bool:
    h = hashlib.sha256(request_id.encode()).hexdigest()[-8:]
    return (int(h, 16) / 0xFFFFFFFF) < rate


def review_reason(decision: Decision, sampled: bool) -> str | None:
    if decision.recommended_action in ("escalate", "remove"):
        return "severe"
    if decision.label != "neutral" and decision.confidence < 0.6:
        return "low_confidence"
    if sampled:
        return "sampled"
    return None


def record_request(
    db: Session,
    *,
    request_id: str,
    key: ApiKeyContext,
    endpoint: str,
    language_requested: str,
    language_detected: str,
    out: DetectorOutput,
    decision: Decision,
    input_text: str,
    context: dict | None,
    latency_ms: int,
    reason: str | None,
    input_hash: str | None = None,
    image_phash: str | None = None,
) -> None:
    explanation = out.explanation.model_dump()
    if not key.store_inputs:
        # spec 13: with store_inputs off no copy of the text is persisted, including spans.
        explanation = redact_explanation(explanation)
    db.add(
        RequestRecord(
            id=request_id,
            api_key_id=key.id,
            endpoint=endpoint,
            model_version=out.model_version,
            language_requested=language_requested,
            language_detected=language_detected,
            label=decision.label,
            scores=decision.scores,
            confidence=decision.confidence,
            target_groups=list(decision.target_groups),
            policy_category=decision.policy_category,
            severity=decision.severity,
            recommended_action=decision.recommended_action,
            needs_review=reason is not None,
            explanation=explanation,
            input_hash=input_hash or hashlib.sha256(input_text.encode()).hexdigest(),
            image_phash=image_phash,
            input_text=input_text if key.store_inputs else None,
            context=context,
            latency_ms=latency_ms,
        )
    )
    if reason is not None:
        db.add(ReviewItem(id=new_id("rev"), request_id=request_id, reason=reason))
    db.commit()
