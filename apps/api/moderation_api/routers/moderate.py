from datetime import UTC, datetime
from time import perf_counter

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext
from moderation_api.db.session import get_db
from moderation_api.detectors.base import DetectorInput
from moderation_api.errors import ApiError
from moderation_api.normalize import normalize
from moderation_api.policy import decide
from moderation_api.ratelimit import rate_limit
from moderation_api.schemas.common import Decision, ExplanationOut
from moderation_api.schemas.moderate import (
    LANGUAGES,
    TextModerationRequest,
    TextModerationResponse,
)
from moderation_api.services.explanations import complete_explanation
from moderation_api.services.logging import record_request, review_reason, sample_hit

router = APIRouter(prefix="/v1")


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@router.post("/moderate/text", response_model=TextModerationResponse)
def moderate_text(
    body: TextModerationRequest,
    request: Request,
    background: BackgroundTasks,
    key: ApiKeyContext = Depends(rate_limit),
    db: Session = Depends(get_db),
) -> TextModerationResponse:
    settings = request.app.state.settings
    registry = request.app.state.registry
    t0 = perf_counter()
    request_id = request.state.request_id

    if len(body.text) > settings.max_text_chars:
        raise ApiError(
            413, "payload_too_large", f"text exceeds {settings.max_text_chars} characters"
        )
    if body.language not in LANGUAGES:
        raise ApiError(422, "unsupported_language", "language must be one of auto, en, ur, ur-Latn")

    lang = body.language if body.language != "auto" else request.app.state.langid.detect(body.text)
    normalized = normalize(body.text)
    inp = DetectorInput(text=body.text, normalized_text=normalized, language=lang)
    out = registry.run("text", inp, settings.detector_timeout_s)
    sampled = sample_hit(request_id, settings.review_sample_rate)
    pol = decide(out.label, out.scores, out.target_groups, normalized, sample_hit=sampled)
    decision = Decision(
        label=out.label,
        scores=out.scores,
        confidence=out.scores[out.label],
        target_groups=out.target_groups,
        **pol.model_dump(),
    )
    latency_ms = int((perf_counter() - t0) * 1000)
    record_request(
        db,
        request_id=request_id,
        key=key,
        endpoint="text",
        language_requested=body.language,
        language_detected=lang,
        out=out,
        decision=decision,
        input_text=body.text,
        context=body.context,
        latency_ms=latency_ms,
        reason=review_reason(decision, sampled),
    )
    if out.explanation.method == "pending":
        # Runs after the response is sent; the raw text stays in memory only.
        background.add_task(complete_explanation, request.app, request_id, inp, out)
    return TextModerationResponse(
        request_id=request_id,
        model_version=out.model_version,
        language_detected=lang,
        decision=decision,
        explanation=ExplanationOut(**out.explanation.model_dump()),
        latency_ms=latency_ms,
        created_at=_now_iso(),
    )
