from datetime import UTC, datetime
from time import perf_counter

from fastapi import APIRouter, Depends, Request

from moderation_api.auth import ApiKeyContext
from moderation_api.detectors.base import DetectorInput
from moderation_api.errors import ApiError
from moderation_api.langid import detect_language
from moderation_api.normalize import normalize
from moderation_api.policy import decide
from moderation_api.ratelimit import rate_limit
from moderation_api.schemas.common import Decision, ExplanationOut
from moderation_api.schemas.moderate import (
    LANGUAGES,
    TextModerationRequest,
    TextModerationResponse,
)

router = APIRouter(prefix="/v1")


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@router.post("/moderate/text", response_model=TextModerationResponse)
def moderate_text(
    body: TextModerationRequest,
    request: Request,
    key: ApiKeyContext = Depends(rate_limit),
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

    lang = body.language if body.language != "auto" else detect_language(body.text)
    normalized = normalize(body.text)
    out = registry.run(
        "text",
        DetectorInput(text=body.text, normalized_text=normalized, language=lang),
        settings.detector_timeout_s,
    )
    pol = decide(out.label, out.scores, out.target_groups, normalized)
    decision = Decision(
        label=out.label,
        scores=out.scores,
        confidence=out.scores[out.label],
        target_groups=out.target_groups,
        **pol.model_dump(),
    )
    explanation = ExplanationOut(**out.explanation.model_dump())
    latency_ms = int((perf_counter() - t0) * 1000)
    return TextModerationResponse(
        request_id=request_id,
        model_version=out.model_version,
        language_detected=lang,
        decision=decision,
        explanation=explanation,
        latency_ms=latency_ms,
        created_at=_now_iso(),
    )
