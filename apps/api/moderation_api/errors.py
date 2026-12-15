from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from moderation_api.detectors.registry import DetectorTimeout, DetectorUnavailable
from moderation_api.ids import new_id

ERROR_BASE = "https://docs.moderation-api.local/errors"

_TITLES = {
    "validation_error": "Request validation failed",
    "unauthorized": "Missing or invalid API key",
    "key_revoked": "API key revoked",
    "key_creation_failed": "Key creation failed",
    "payload_too_large": "Payload too large",
    "unsupported_media_type": "Unsupported media type",
    "unsupported_language": "Unsupported language",
    "rate_limited": "Rate limit exceeded",
    "not_found": "Not found",
    "internal_error": "Internal server error",
    "detector_unavailable": "Detector unavailable",
    "rate_limiter_unavailable": "Rate limiter unavailable",
    "forbidden": "Forbidden",
    "conflict": "Conflict",
    "promotion_blocked": "Promotion blocked",
}


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        type_: str,
        detail: str,
        headers: dict | None = None,
        extra: dict | None = None,
    ):
        self.status = status
        self.type = type_
        self.title = _TITLES.get(type_, type_)
        self.detail = detail
        self.headers = headers or {}
        self.extra = extra or {}


def problem(request: Request, status: int, type_: str, detail: str, **extra) -> JSONResponse:
    rid = getattr(request.state, "request_id", None) or new_id("req")
    body = {
        "type": f"{ERROR_BASE}/{type_}",
        "title": _TITLES.get(type_, type_),
        "status": status,
        "detail": detail,
        "instance": request.url.path,
        "request_id": rid,
        **extra,
    }
    return JSONResponse(body, status_code=status, media_type="application/problem+json")


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        resp = problem(request, exc.status, exc.type, exc.detail, **exc.extra)
        for k, v in exc.headers.items():
            resp.headers[k] = v
        return resp

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return problem(request, 400, "validation_error", "Body failed validation", errors=errors)

    @app.exception_handler(DetectorTimeout)
    async def _timeout(request: Request, exc: DetectorTimeout):
        return problem(request, 503, "detector_unavailable", str(exc))

    @app.exception_handler(DetectorUnavailable)
    async def _unavailable(request: Request, exc: DetectorUnavailable):
        return problem(request, 503, "detector_unavailable", str(exc))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        return problem(request, 500, "internal_error", "Unexpected error; quote request_id")
