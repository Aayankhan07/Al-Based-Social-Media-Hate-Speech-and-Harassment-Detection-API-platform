"""Serves the locally loaded image detector over HTTP (spec 07 Serving, spec 11 image-detector).

Run: uvicorn --factory moderation_api.detector_server:create_detector_app --port 8001. Reads the
same settings as the API (TEXT_DETECTOR, IMAGE_DETECTOR, IMAGE_MODEL_PATH, IMAGE_DEVICE,
DETECTOR_SHARED_TOKEN); it does not use the database.

Error bodies are fixed strings: they never echo request content (the server may be public).
"""

import hmac

from fastapi import Depends, FastAPI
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


class _NoDetector(Exception):
    pass


# DECISION: /v1/explain carries the image plus the detector output, so one cap serves every
# route: base64 of the largest image plus a fixed allowance for the rest of the JSON.
BODY_ALLOWANCE = 1024 * 1024


def max_body_bytes(settings: Settings) -> int:
    return (settings.max_image_bytes + 2) // 3 * 4 + BODY_ALLOWANCE


class _GuardMiddleware:
    """Pure ASGI (BaseHTTPMiddleware would buffer the body): token first, then the size cap.

    /health is open. Every other path needs the bearer token before a byte of the body is read,
    and a body over the cap is refused by its Content-Length or, for chunked bodies, as soon as
    the bytes received pass the cap. Error bodies are fixed text.
    """

    def __init__(self, app, *, token: str, max_bytes: int) -> None:
        self.app, self.token, self.max_bytes = app, token.encode(), max_bytes

    @staticmethod
    async def _reply(send, status: int, error: str) -> None:
        body = b'{"error":"%s"}' % error.encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    def _authorized(self, headers: dict[bytes, bytes]) -> bool:
        if not self.token:
            return True
        given = headers.get(b"authorization", b"")
        if not given.startswith(b"Bearer "):
            return False
        # Bytes: compare_digest raises TypeError on non-ASCII str.
        return hmac.compare_digest(given[len(b"Bearer ") :].strip(), self.token)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/health":
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        if not self._authorized(headers):
            await self._reply(send, 401, "unauthorized")
            return
        declared = headers.get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await self._reply(send, 413, "payload_too_large")
            return
        received = 0
        refused = False

        async def counting_receive():
            nonlocal received, refused
            message = await receive()
            if message["type"] == "http.request" and not refused:
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # DECISION: answer here and report a disconnect to the app. An exception
                    # from receive() would be turned into a 400 by FastAPI's body parsing.
                    refused = True
                    await self._reply(send, 413, "payload_too_large")
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message):
            if not refused:  # the app's own reply to the aborted body is dropped
                await send(message)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except Exception:
            if not refused:
                raise


def create_detector_app(settings: Settings | None = None) -> FastAPI:
    # Never proxy to another detector server: this process runs the model itself.
    settings = (settings or get_settings()).model_copy(update={"image_detector_url": ""})
    app = FastAPI(title="Moderation image detector", version="1.0.0")
    app.state.settings = settings
    registry = DetectorRegistry(settings)
    registry.load_all()
    app.state.registry = registry
    app.add_middleware(
        _GuardMiddleware,
        token=settings.detector_shared_token,
        max_bytes=max_body_bytes(settings),
    )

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

    @app.post("/v1/predict", dependencies=[Depends(_require_detector)])
    def predict(body: WireInput) -> dict:
        out = registry.run("image", decode_input(body), settings.image_detector_timeout_s)
        return out.model_dump()

    @app.post("/v1/explain", dependencies=[Depends(_require_detector)])
    def explain(body: ExplainBody) -> dict:
        return registry.explain("image", decode_input(body.input), body.output).model_dump()

    return app
