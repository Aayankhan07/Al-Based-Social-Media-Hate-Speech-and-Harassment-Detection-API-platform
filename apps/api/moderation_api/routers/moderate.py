import base64
import binascii
import hashlib
from datetime import UTC, datetime
from time import perf_counter

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext
from moderation_api.db.session import get_db
from moderation_api.detectors.base import DetectorInput
from moderation_api.detectors.image_utils import InvalidImage, sniff_image_type
from moderation_api.errors import ApiError
from moderation_api.normalize import normalize
from moderation_api.policy import decide
from moderation_api.ratelimit import rate_limit
from moderation_api.schemas.common import Decision, ExplanationOut
from moderation_api.schemas.moderate import (
    LANGUAGES,
    ImageModerationJson,
    ImageModerationResponse,
    TextModerationRequest,
    TextModerationResponse,
)
from moderation_api.services.explanations import complete_explanation
from moderation_api.services.logging import record_request, review_reason, sample_hit
from moderation_api.services.shadow import run_shadow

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

    normalized = normalize(body.text)
    lang = body.language if body.language != "auto" else request.app.state.langid.detect(normalized)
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
    if registry.shadow("text") is not None:
        # Runs after the response is sent; the shadow sees exactly the live input.
        background.add_task(run_shadow, request.app, request_id, "text", inp)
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


async def _read_image_request(request: Request) -> tuple[bytes, str | None, str]:
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("image")
        if upload is None or isinstance(upload, str):
            raise ApiError(400, "validation_error", "multipart field 'image' is required")
        data = await upload.read()
        caption = form.get("caption")
        language = form.get("language")
        if not all(v is None or isinstance(v, str) for v in (caption, language)):
            raise ApiError(400, "validation_error", "'caption' and 'language' must be text fields")
        caption = caption or None
        language = language or "auto"
    else:
        try:
            body = ImageModerationJson.model_validate(await request.json())
        except (ValidationError, ValueError) as e:
            raise ApiError(
                400, "validation_error", "body must be multipart or JSON with image_base64"
            ) from e
        try:
            data = base64.b64decode(body.image_base64, validate=True)
        except (binascii.Error, ValueError) as e:
            raise ApiError(400, "validation_error", "image_base64 is not valid base64") from e
        caption, language = body.caption, body.language
    if caption is not None and len(caption) > 2000:
        raise ApiError(400, "validation_error", "caption exceeds 2000 characters")
    return data, caption, language


@router.post("/moderate/image", response_model=ImageModerationResponse)
async def moderate_image(
    request: Request,
    background: BackgroundTasks,
    key: ApiKeyContext = Depends(rate_limit),
    db: Session = Depends(get_db),
) -> ImageModerationResponse:
    limit = request.app.state.settings.max_image_bytes * 4 // 3 + 64 * 1024
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise ApiError(413, "payload_too_large", "request body is too large")
    data, caption, language = await _read_image_request(request)
    return await run_in_threadpool(
        _moderate_image, request, background, key, db, data, caption, language
    )


def _moderate_image(request, background, key, db, data, caption, language):
    settings = request.app.state.settings
    registry = request.app.state.registry
    t0 = perf_counter()
    request_id = request.state.request_id
    if len(data) > settings.max_image_bytes:
        raise ApiError(413, "payload_too_large", f"image exceeds {settings.max_image_bytes} bytes")
    if sniff_image_type(data) is None:
        raise ApiError(415, "unsupported_media_type", "image must be PNG, JPEG or WEBP")
    if language not in LANGUAGES:
        raise ApiError(422, "unsupported_language", "language must be one of auto, en, ur, ur-Latn")
    if not registry.has("image"):
        raise ApiError(503, "detector_unavailable", "image detector is not enabled")

    inp = DetectorInput(
        image=data, caption=caption, language=None if language == "auto" else language
    )
    try:
        out = registry.run("image", inp, settings.image_detector_timeout_s)
    except InvalidImage as e:
        raise ApiError(415, "unsupported_media_type", "could not decode the image") from e
    ocr_text = out.extra.get("ocr_text", "")
    text = " ".join(p for p in (ocr_text, caption) if p)
    normalized = normalize(text)
    if language != "auto":
        lang = language
    elif text.strip():
        lang = request.app.state.langid.detect(normalized)
    else:
        lang = "und"  # DECISION: nothing readable to identify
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
        endpoint="image",
        language_requested=language,
        language_detected=lang,
        out=out,
        decision=decision,
        input_text=text,
        input_hash=hashlib.sha256(data).hexdigest(),
        context=None,
        latency_ms=latency_ms,
        reason=review_reason(decision, sampled),
    )
    if out.explanation.method == "pending":
        background.add_task(complete_explanation, request.app, request_id, inp, out, "image")
    return ImageModerationResponse(
        request_id=request_id,
        model_version=out.model_version,
        language_detected=lang,
        ocr_text=ocr_text,
        decision=decision,
        explanation=ExplanationOut(**out.explanation.model_dump()),
        latency_ms=latency_ms,
        created_at=_now_iso(),
    )
