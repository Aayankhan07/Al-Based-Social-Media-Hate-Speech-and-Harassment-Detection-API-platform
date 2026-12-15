import math
import threading
import time
from collections.abc import Callable

from fastapi import Depends, Request, Response

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.errors import ApiError


class TokenBucketLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._state: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_ts)

    def check(self, key_id: str, per_min: int) -> tuple[bool, int, int]:
        rate = per_min / 60.0
        now = self._clock()
        with self._lock:
            tokens, last = self._state.get(key_id, (float(per_min), now))
            tokens = min(float(per_min), tokens + (now - last) * rate)
            if tokens >= 1.0:
                tokens -= 1.0
                self._state[key_id] = (tokens, now)
                return True, int(tokens), 0
            self._state[key_id] = (tokens, now)
            return False, 0, max(1, math.ceil((1.0 - tokens) / rate))


def rate_limit(
    request: Request,
    response: Response,
    key: ApiKeyContext = Depends(require_api_key),
) -> ApiKeyContext:
    limiter: TokenBucketLimiter = request.app.state.limiter
    allowed, remaining, retry = limiter.check(key.id, key.rate_limit_per_min)
    response.headers["X-RateLimit-Limit"] = str(key.rate_limit_per_min)
    response.headers["X-RateLimit-Remaining"] = str(remaining)
    if not allowed:
        from moderation_api.observability import RATE_LIMITED

        RATE_LIMITED.inc()
        raise ApiError(
            429,
            "rate_limited",
            f"{key.rate_limit_per_min} requests per minute allowed for this key",
            headers={
                "Retry-After": str(retry),
                "X-RateLimit-Limit": str(key.rate_limit_per_min),
                "X-RateLimit-Remaining": "0",
            },
        )
    return key
