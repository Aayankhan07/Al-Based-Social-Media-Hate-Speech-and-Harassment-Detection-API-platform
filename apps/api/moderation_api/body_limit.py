"""Request-body cap, pure ASGI (BaseHTTPMiddleware would buffer the body).

`enforce_cap` is the logic shared by the API (`BodyLimitMiddleware`) and the image-detector
server (`detector_server._GuardMiddleware`): a body over the cap is refused by its Content-Length
or, for chunked bodies and a Content-Length that cannot be trusted, as soon as the bytes received
pass the cap.
"""

from collections.abc import Awaitable, Callable

from starlette.requests import Request

from moderation_api.errors import problem
from moderation_api.settings import Settings

Send = Callable[[dict], Awaitable[None]]

# Per-message allowance (id, author_id, reply_to, timestamp and the JSON punctuation) and the
# allowance for the rest of a body (language, context, keys).
MESSAGE_ALLOWANCE = 2 * 1024
BODY_ALLOWANCE = 64 * 1024
MIN_JSON_CAP = 256 * 1024


async def enforce_cap(app, scope, receive, send, *, max_bytes: int, refuse) -> None:
    """Run `app`; answer through `refuse(send)` (a 413) when the body is over `max_bytes`."""
    declared = dict(scope["headers"]).get(b"content-length", b"")
    if declared.isdigit() and int(declared) > max_bytes:
        await refuse(send)
        return
    received = 0
    refused = False

    async def counting_receive():
        nonlocal received, refused
        message = await receive()
        if message["type"] == "http.request" and not refused:
            received += len(message.get("body", b""))
            if received > max_bytes:
                # DECISION: answer here and report a disconnect to the app. An exception
                # from receive() would be turned into a 400 by FastAPI's body parsing.
                refused = True
                await refuse(send)
                return {"type": "http.disconnect"}
        return message

    async def guarded_send(message):
        if not refused:  # the app's own reply to the aborted body is dropped
            await send(message)

    try:
        await app(scope, counting_receive, guarded_send)
    except Exception:
        if not refused:
            raise


def api_body_cap(settings: Settings, path: str) -> int:
    """Largest body accepted for a path, derived from the settings (read on every request)."""
    if path == "/v1/moderate/image":
        # Base64 of the largest image plus 64 KiB for the caption and form fields; a multipart
        # body (raw bytes plus boundaries) is smaller than this.
        return settings.max_image_bytes * 4 // 3 + BODY_ALLOWANCE
    # Escaped ASCII JSON spends 6 bytes on a BMP character and 12 on an astral one (a surrogate
    # pair), so the worst valid text is max_text_chars * 12 bytes.
    text_cap = settings.max_text_chars * 12
    if path == "/v1/moderate/thread":
        return settings.max_thread_messages * (text_cap + MESSAGE_ALLOWANCE) + BODY_ALLOWANCE
    return max(MIN_JSON_CAP, text_cap + BODY_ALLOWANCE)


class BodyLimitMiddleware:
    """Refuses an oversized body before it is parsed and before authentication.

    Added first (innermost), so the per-address limiter runs before it and the 413 still gets
    CORS headers, X-Request-Id, an access-log line and HTTP metrics from the middleware around it.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        settings = scope["app"].state.settings
        cap = api_body_cap(settings, scope["path"])

        async def refuse(send_) -> None:
            resp = problem(
                Request(scope), 413, "payload_too_large", f"request body exceeds {cap} bytes"
            )

            async def no_receive():
                return {"type": "http.disconnect"}

            await resp(scope, no_receive, send_)

        await enforce_cap(self.app, scope, receive, send, max_bytes=cap, refuse=refuse)
