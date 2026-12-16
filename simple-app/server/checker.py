"""The checker behind the simple web page: text and/or an image in, one plain answer out.

It reuses the detectors and policy rules of apps/api, without keys, accounts or a database.
Nothing that is checked gets stored. Run it on the loopback address only: the web page is its
one client, and it has no login or rate limit.
"""

import logging
import os
import threading
from pathlib import Path

from fastapi import FastAPI, Form, UploadFile
from fastapi.responses import JSONResponse
from moderation_api.detectors.base import DetectorInput
from moderation_api.detectors.image_utils import InvalidImage, sniff_image_type
from moderation_api.detectors.registry import DetectorRegistry, DetectorTimeout
from moderation_api.langid import build_langid
from moderation_api.normalize import normalize
from moderation_api.policy import decide, decide_image
from moderation_api.settings import Settings

DATA = Path(__file__).resolve().parents[2] / "data"
MAX_TEXT_CHARS = 10_000
MAX_IMAGE_BYTES = 5 * 1024 * 1024
log = logging.getLogger("checker")


def _settings(stub: bool) -> Settings:
    # _env_file=None: never pick up the main API's .env, which holds its database secrets.
    if stub:
        return Settings(
            _env_file=None, text_detector="stub", image_detector="stub", langid_detector="heuristic"
        )
    return Settings(
        _env_file=None,
        text_detector="onnx",
        text_model_path=os.getenv("TEXT_MODEL_PATH", str(DATA / "artifacts-phase2/text")),
        image_detector="clip",
        image_model_path=os.getenv("IMAGE_MODEL_PATH", str(DATA / "artifacts/image")),
        langid_detector="charngram",
        langid_model_path=os.getenv("LANGID_MODEL_PATH", str(DATA / "artifacts-langid")),
        # Long on purpose: a timed-out check keeps running, so on a slow computer retries would
        # pile up. The image lock below relies on checks really being finished.
        image_detector_timeout_s=600,
        # Nothing here shows explanations, so they are never computed.
        text_explanations="deferred",
        shadow_text_detector="none",
        thread_detector="none",
        image_detector_url="",
    )


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _answer(out, pol, language: str | None, words_read: str | None) -> dict:
    threat = pol.policy_category == "threat"
    return {
        "verdict": "threat" if threat else "safe" if out.label == "neutral" else out.label,
        # A threat comes from a word list, so the model's score would describe something else.
        "confidence": None if threat else out.scores[out.label],
        "language": language,
        "needs_person": pol.recommended_action == "escalate",
        "words_read": words_read,
        "model_version": out.model_version,
    }


def create_app(stub: bool | None = None) -> FastAPI:
    settings = _settings(os.getenv("CHECKER_STUB") == "1" if stub is None else stub)
    registry = DetectorRegistry(settings)
    registry.load_all()
    langid = build_langid(settings)
    app = FastAPI(title="Simple checker", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.registry = registry
    # One image at a time: each check needs a lot of memory and all the processor.
    image_lock = app.state.image_lock = threading.Lock()

    def check_text(text: str) -> dict:
        normalized = normalize(text)
        language = langid.detect(normalized)
        inp = DetectorInput(text=text, normalized_text=normalized, language=language)
        out = registry.run("text", inp, settings.detector_timeout_s)
        pol = decide(out.label, out.scores, out.target_groups, normalized)
        return _answer(out, pol, language, None)

    def check_image(image: bytes, text: str) -> dict:
        inp = DetectorInput(image=image, caption=text or None)
        out = registry.run("image", inp, settings.image_detector_timeout_s)
        words_read = out.extra.get("ocr_text", "")
        normalized = normalize(" ".join(p for p in (words_read, text) if p))
        pol = decide_image(
            out.label,
            out.scores,
            out.target_groups,
            normalized,
            text_label=out.extra.get("text_label"),
        )
        language = langid.detect(normalized) if normalized.strip() else None
        return _answer(out, pol, language, words_read)

    @app.get("/health")
    def health() -> dict:
        return registry.versions()

    @app.post("/check")
    def check(text: str = Form(""), image: UploadFile | None = None):
        text = text.strip()
        if len(text) > MAX_TEXT_CHARS:
            return _error(413, f"The text is too long. The limit is {MAX_TEXT_CHARS:,} characters.")
        data = image.file.read(MAX_IMAGE_BYTES + 1) if image else b""
        if not text and not data:
            return _error(400, "Write some text or choose an image first.")
        if len(data) > MAX_IMAGE_BYTES:
            return _error(413, "The image is too big. The limit is 5 MB.")
        if data and sniff_image_type(data) is None:
            return _error(415, "Please use a PNG, JPEG or WEBP image.")
        if data and not image_lock.acquire(blocking=False):
            return _error(503, "Another image is still being checked. Please wait a moment.")
        try:
            return check_image(data, text) if data else check_text(text)
        except InvalidImage:
            return _error(415, "This image could not be opened. It may be damaged.")
        except DetectorTimeout:
            return _error(503, "The check took too long. Please try again.")
        except Exception as e:
            # Only the error type: a message could contain the text that was checked.
            log.error("check failed: %s", type(e).__name__)
            return _error(503, "The check failed. Please try again.")
        finally:
            if data:
                image_lock.release()

    return app
