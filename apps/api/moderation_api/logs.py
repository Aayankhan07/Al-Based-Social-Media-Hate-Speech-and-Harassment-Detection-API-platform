"""One structured JSON log line per HTTP request (spec 11). Never logs request text."""

import contextvars
import logging
from time import perf_counter
from typing import TextIO

import structlog
from starlette.middleware.base import BaseHTTPMiddleware

SKIP_PATHS = ("/health", "/metrics")

# A mutable dict per request. Handlers run in a worker thread with a copy of this context, so
# they add fields by mutating the dict (the copy points at the same object).
_fields: contextvars.ContextVar[dict | None] = contextvars.ContextVar("log_fields", default=None)


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> None:
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        # Passed straight through (None allowed) so stdout is looked up when the logger is made.
        logger_factory=structlog.PrintLoggerFactory(stream),
        cache_logger_on_first_use=False,
    )


def log_fields() -> dict:
    fields = _fields.get()
    return fields if fields is not None else {}


class AccessLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.url.path in SKIP_PATHS:
            return await call_next(request)
        fields: dict = {}
        token = _fields.set(fields)
        t0 = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            _fields.reset(token)
            structlog.get_logger("access").info(
                "request",
                request_id=getattr(request.state, "request_id", None),
                method=request.method,
                path=request.url.path,
                status=status,
                latency_ms=int((perf_counter() - t0) * 1000),
                **fields,
            )
