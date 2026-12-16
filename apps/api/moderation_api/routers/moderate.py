import base64
import binascii
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from time import perf_counter

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext
from moderation_api.db.session import get_db
from moderation_api.detectors.base import DetectorInput, ThreadMessage
from moderation_api.detectors.image_utils import InvalidImage, sniff_image_type
from moderation_api.errors import ApiError
from moderation_api.normalize import normalize
from moderation_api.policy import decide, decide_image
from moderation_api.ratelimit import rate_limit
from moderation_api.schemas.common import Decision, ExplanationOut
from moderation_api.schemas.moderate import (
    LANGUAGES,
    ImageModerationJson,
    ImageModerationResponse,
    TextModerationRequest,
    TextModerationResponse,
    ThreadAuthorOut,
    ThreadEdgeOut,
    ThreadMessageResult,
    ThreadModerationRequest,
    ThreadModerationResponse,
    ThreadSummary,
)
from moderation_api.services import image_match
from moderation_api.services.explanations import complete_explanation
from moderation_api.services.logging import record_request, review_reason, sample_hit
from moderation_api.services.rules import RuleResult, apply_rules, strip_words
from moderation_api.services.shadow import run_shadow
from moderation_api.services.warnings import warning_for

router = APIRouter(prefix="/v1")


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _decision(out, ruled: RuleResult, target_groups=None) -> Decision:
    return Decision(
        label=out.label,
        scores=out.scores,
        confidence=out.scores[out.label],
        target_groups=out.target_groups if target_groups is None else target_groups,
        **ruled.policy.model_dump(),
        rules_applied=ruled.rules_applied,
        matched_words=ruled.matched_words,
    )


def _rest_is_harmless(registry, settings, key: ApiKeyContext, out, normalized: str, lang) -> bool:
    """Whether a flagged text is harmless once the key's allowed words are taken out. Runs the
    model a second time, and only when such a word is present."""
    if out.label == "neutral":
        return False
    rest = strip_words(normalized, key.rules.allow_words)
    if rest is None:
        return False
    if not rest.strip():
        return True
    rest = normalize(rest)
    again = registry.run(
        "text",
        DetectorInput(text=rest, normalized_text=rest, language=lang),
        settings.detector_timeout_s,
    )
    return decide(again.label, again.scores, again.target_groups, rest).recommended_action == (
        "allow"
    )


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
    ruled = apply_rules(
        pol,
        out.label,
        out.scores,
        normalized,
        key.rules,
        rest_is_harmless=_rest_is_harmless(registry, settings, key, out, normalized, lang),
    )
    decision = _decision(out, ruled)
    reason = review_reason(decision, sampled)
    decision.needs_review = reason is not None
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
        reason=reason,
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
        warning=warning_for(decision.recommended_action, lang),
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
    # The body-size cap (base64 of max_image_bytes plus 64 KiB) is enforced before this runs, by
    # BodyLimitMiddleware.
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
    sha256 = hashlib.sha256(data).hexdigest()
    # A caption can change what a picture means, so captioned images are never matched.
    phash = None if caption else image_match.fingerprint(data) or ""
    known, lookalike = (None, False) if caption else image_match.lookup(db, sha256, phash or None)
    try:
        out = (
            image_match.known_output(known)
            if known
            else registry.run("image", inp, settings.image_detector_timeout_s)
        )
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
    pol = decide_image(
        out.label,
        out.scores,
        out.target_groups,
        normalized,
        text_label=out.extra.get("text_label"),
        sample_hit=sampled,
    )
    if known:
        ruled = RuleResult(pol, ["known_image"])
    else:
        # Allowed words are not used here: they say nothing about the picture.
        ruled = apply_rules(pol, out.label, out.scores, normalized, key.rules)
        if lookalike and ruled.policy.recommended_action in ("allow", "flag"):
            ruled = _ask_a_person(ruled)
    decision = _decision(out, ruled)
    # A person already decided on a known image, so it does not go back to the queue.
    reason = None if known else review_reason(decision, sampled)
    decision.needs_review = reason is not None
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
        input_hash=sha256,
        image_phash=phash,
        context=None,
        latency_ms=latency_ms,
        reason=reason,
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
        warning=warning_for(decision.recommended_action, lang),
        latency_ms=latency_ms,
        created_at=_now_iso(),
    )


def _ask_a_person(ruled: RuleResult) -> RuleResult:
    pol = ruled.policy
    update = {"recommended_action": "escalate", "severity": "medium"}
    if pol.policy_category == "none":
        update["policy_category"] = "unspecified"
    return RuleResult(
        pol.model_copy(update=update),
        [*ruled.rules_applied, "similar_image"],
        ruled.matched_words,
    )


def _validate_thread(body: ThreadModerationRequest, settings) -> None:
    if len(body.messages) > settings.max_thread_messages:
        raise ApiError(
            413, "payload_too_large", f"thread exceeds {settings.max_thread_messages} messages"
        )
    if any(len(m.text) > settings.max_text_chars for m in body.messages):
        raise ApiError(
            413, "payload_too_large", f"a message exceeds {settings.max_text_chars} characters"
        )
    if body.language not in LANGUAGES:
        raise ApiError(422, "unsupported_language", "language must be one of auto, en, ur, ur-Latn")
    ids = [m.id for m in body.messages]
    if len(set(ids)) != len(ids):
        raise ApiError(400, "validation_error", "message ids must be unique")
    known = set(ids)
    if any(m.reply_to is not None and m.reply_to not in known for m in body.messages):
        raise ApiError(
            400, "validation_error", "reply_to must be the id of a message in the thread"
        )
    names = (body.context or {}).get("display_names")
    if names is not None and not (
        isinstance(names, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in names.items())
    ):
        raise ApiError(
            400, "validation_error", "context.display_names must map display names to author ids"
        )


def _message_result(p, routed: bool, key: ApiKeyContext) -> ThreadMessageResult:
    o = p.output
    pol = decide(o.label, o.scores, o.target_groups, p.normalized_text)
    decision = _decision(o, apply_rules(pol, o.label, o.scores, p.normalized_text, key.rules))
    # DECISION: needs_review means "this request was routed to review"; only the thread is queued.
    decision.needs_review = routed
    return ThreadMessageResult(
        id=p.id,
        language_detected=p.language,
        decision=decision,
        explanation=ExplanationOut(**o.explanation.model_dump()),
    )


@router.post("/moderate/thread", response_model=ThreadModerationResponse)
def moderate_thread(
    body: ThreadModerationRequest,
    request: Request,
    key: ApiKeyContext = Depends(rate_limit),
    db: Session = Depends(get_db),
) -> ThreadModerationResponse:
    settings = request.app.state.settings
    registry = request.app.state.registry
    t0 = perf_counter()
    request_id = request.state.request_id
    _validate_thread(body, settings)
    if not registry.has("thread"):
        raise ApiError(503, "detector_unavailable", "thread detector is not enabled")

    inp = DetectorInput(
        messages=[ThreadMessage(**m.model_dump()) for m in body.messages],
        language=None if body.language == "auto" else body.language,
        context=body.context,
    )
    out = registry.run("thread", inp, settings.thread_detector_timeout_s)
    result = out.extra["thread"]
    per = out.extra["messages"]
    sampled = sample_hit(request_id, settings.review_sample_rate)
    # DECISION: threat wording anywhere in the thread counts for the thread decision.
    joined = "\n".join(p.normalized_text for p in per)
    pol = decide(out.label, out.scores, [], joined, sample_hit=sampled)
    ruled = apply_rules(pol, out.label, out.scores, joined, key.rules)
    decision = _decision(out, ruled, target_groups=[])
    reason = review_reason(decision, sampled)
    messages = [_message_result(p, reason is not None, key) for p in per]
    lang = Counter(p.language for p in per).most_common(1)[0][0]
    latency_ms = int((perf_counter() - t0) * 1000)
    record_request(
        db,
        request_id=request_id,
        key=key,
        endpoint="thread",
        language_requested=body.language,
        language_detected=lang,
        out=out,
        decision=decision,
        input_text=json.dumps([m.model_dump() for m in body.messages], ensure_ascii=False),
        context=body.context,
        latency_ms=latency_ms,
        reason=reason,
    )
    return ThreadModerationResponse(
        request_id=request_id,
        model_version=out.model_version,
        messages=messages,
        thread=ThreadSummary(
            harassment_score=result.harassment_score,
            severity=decision.severity,
            recommended_action=decision.recommended_action,
            targets=[ThreadAuthorOut(**a.model_dump()) for a in result.targets],
            offenders=[ThreadAuthorOut(**a.model_dump()) for a in result.offenders],
            pattern=result.pattern,
            edges=[ThreadEdgeOut(**e.model_dump()) for e in result.edges],
        ),
        latency_ms=latency_ms,
        created_at=_now_iso(),
    )
