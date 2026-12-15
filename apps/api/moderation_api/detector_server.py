"""Serves the locally loaded image detector over HTTP (spec 07 Serving, spec 11 image-detector).

Run: uvicorn --factory moderation_api.detector_server:create_detector_app --port 8001. Reads the
same settings as the API (TEXT_DETECTOR, IMAGE_DETECTOR, IMAGE_MODEL_PATH, IMAGE_DEVICE,
DETECTOR_SHARED_TOKEN); it does not use the database.

Error bodies are fixed strings: they never echo request content (the server may be public).
"""

import hmac

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from moderation_api.detectors.base import DetectorOutput
from moderation_api.detectors.image_utils import InvalidImage
from moderation_api.detectors.registry import DetectorRegistry, DetectorTimeout
from moderation_api.detectors.wire import WireInput, decode_input
from moderation_api.settings import Settings, get_settings


class ExplainBody(BaseModel):
    input: WireInput
    output: DetectorOutput


class _Unauthorized(Exception):
    pass


class _NoDetector(Exception):
    pass


def _require_token(request: Request) -> None:
    token = request.app.state.settings.detector_shared_token
    if not token:
        return
    given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    # Bytes: compare_digest raises TypeError on non-ASCII str.
    if not hmac.compare_digest(given.encode(), token.encode()):
        raise _Unauthorized()


def create_detector_app(settings: Settings | None = None) -> FastAPI:
    # Never proxy to another detector server: this process runs the model itself.
    settings = (settings or get_settings()).model_copy(update={"image_detector_url": ""})
    app = FastAPI(title="Moderation image detector", version="1.0.0")
    app.state.settings = settings
    registry = DetectorRegistry(settings)
    registry.load_all()
    app.state.registry = registry

    @app.exception_handler(_Unauthorized)
    async def _unauth(request, exc):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    @app.exception_handler(_NoDetector)
    async def _no_detector(request, exc):
        return JSONResponse({"error": "detector_unavailable"}, status_code=503)

    @app.exception_handler(InvalidImage)
    async def _invalid(request, exc):
        # Fixed text: a detector's message could quote the input.
        return JSONResponse({"error": "invalid_image", "detail": "invalid image"}, status_code=415)

    @app.exception_handler(DetectorTimeout)
    async def _timeout(request, exc):
        return JSONResponse({"error": "timeout", "detail": "detector timed out"}, status_code=503)

    @app.exception_handler(RequestValidationError)
    async def _validation(request, exc):
        # The default handler echoes the offending input.
        return JSONResponse({"error": "validation_error"}, status_code=422)

    @app.get("/health")
    def health() -> JSONResponse:
        status = registry.health().get("image", "missing")
        body = {
            "status": status,
            "detector": "image",
            "version": registry.get("image").version if registry.has("image") else "",
            "device": settings.image_device,
        }
        return JSONResponse(body, status_code=200 if status == "ok" else 503)

    def _require_detector() -> None:
        if not registry.has("image"):
            raise _NoDetector()

    @app.post("/v1/predict", dependencies=[Depends(_require_token), Depends(_require_detector)])
    def predict(body: WireInput) -> dict:
        out = registry.run("image", decode_input(body), settings.image_detector_timeout_s)
        return out.model_dump()

    @app.post("/v1/explain", dependencies=[Depends(_require_token), Depends(_require_detector)])
    def explain(body: ExplainBody) -> dict:
        return registry.explain("image", decode_input(body.input), body.output).model_dump()

    return app
