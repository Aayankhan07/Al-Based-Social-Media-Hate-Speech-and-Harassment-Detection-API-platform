import logging
import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

import sqlalchemy as sa
from fastapi import Depends, Request, Response
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.db.models import RateLimitBucket
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError

log = logging.getLogger(__name__)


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


def _bucket_statement(key_id: str, per_min: int, now: float, dialect=postgresql):
    """One atomic upsert that refills, takes a token if there is one, and reports which.

    The refill uses CASE rather than LEAST/GREATEST so the same SQL runs on SQLite and
    Postgres. Inside DO UPDATE the table's columns are the stored row and `excluded` holds the
    new clock reading.
    """
    t = RateLimitBucket.__table__
    cap = sa.cast(sa.literal(float(per_min)), sa.Float)
    rate = sa.cast(sa.literal(per_min / 60.0), sa.Float)
    first_ok = per_min >= 1
    ins = dialect.insert(t).values(
        key_id=key_id,
        tokens=float(per_min - 1 if first_ok else per_min),
        updated_s=now,
        allowed=first_ok,
    )
    new_s = ins.excluded.updated_s
    # DECISION: a clock that runs behind (another replica) never moves updated_s back.
    elapsed = sa.case((new_s > t.c.updated_s, new_s - t.c.updated_s), else_=0.0)
    grown = t.c.tokens + elapsed * rate
    refilled = sa.case((grown > cap, cap), else_=grown)
    take = refilled >= 1.0
    upsert = ins.on_conflict_do_update(
        index_elements=["key_id"],
        set_={
            "tokens": sa.case((take, refilled - 1.0), else_=refilled),
            "allowed": sa.case((take, sa.true()), else_=sa.false()),
            "updated_s": sa.case((new_s > t.c.updated_s, new_s), else_=t.c.updated_s),
        },
    )
    return upsert.returning(t.c.tokens, t.c.allowed)


class PostgresTokenBucketLimiter:
    """Token bucket kept in `rate_limit_buckets`, so every API replica shares it (spec 11).

    One database round trip per request: a single INSERT ... ON CONFLICT DO UPDATE ...
    RETURNING. On Postgres it runs in AUTOCOMMIT (no BEGIN/COMMIT round trips). The call runs
    on a small thread pool and is waited on for at most `timeout_s`; a slow or unreachable
    database gives 503 `rate_limiter_unavailable`, never a pass-through.
    """

    def __init__(
        self,
        session_factory,
        clock: Callable[[], float] = time.time,
        timeout_s: float = 5.0,
        max_workers: int = 4,
    ) -> None:
        self._engine = session_factory.kw["bind"]
        self._clock = clock
        self._timeout_s = timeout_s
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ratelimit")

    def _run(self, key_id: str, per_min: int) -> tuple[float, bool]:
        dialect = postgresql if self._engine.dialect.name == "postgresql" else sqlite
        stmt = _bucket_statement(key_id, per_min, self._clock(), dialect)
        if self._engine.dialect.name == "postgresql":
            # Reset to the pool's normal isolation level by SQLAlchemy on release.
            with self._engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
                tokens, allowed = conn.execute(stmt).one()
        else:  # SQLite (tests): a transaction of its own, independent of the request session
            with self._engine.begin() as conn:
                tokens, allowed = conn.execute(stmt).one()
        return float(tokens), bool(allowed)

    def check(self, key_id: str, per_min: int) -> tuple[bool, int, int]:
        unavailable = ApiError(
            503,
            "rate_limiter_unavailable",
            "The rate limiter is unavailable; retry shortly",
            headers={"Retry-After": "1"},
        )
        future = self._pool.submit(self._run, key_id, per_min)
        try:
            tokens, allowed = future.result(timeout=self._timeout_s)
        except FutureTimeout:
            future.cancel()  # a check still queued must not spend a token later
            log.warning("rate limiter timed out after %.1fs", self._timeout_s)
            raise unavailable from None
        except SQLAlchemyError as e:
            log.warning("rate limiter database error: %s", type(e).__name__)
            raise unavailable from None
        if allowed:
            return True, int(tokens), 0
        return False, 0, max(1, math.ceil((1.0 - tokens) / (per_min / 60.0)))


def _warm_up(engine) -> None:
    """Open one pooled connection now so the first request does not pay the connect time.

    A failure only logs a warning (no SQL, no parameters); start-up continues.
    """
    try:
        with engine.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
    except Exception as e:
        log.warning("rate limiter warm-up failed: %s", type(e).__name__)


def build_limiter(settings, session_factory):
    if settings.rate_limit_backend == "memory":
        return TokenBucketLimiter()
    if settings.rate_limit_backend == "postgres":
        limiter = PostgresTokenBucketLimiter(
            session_factory, timeout_s=settings.rate_limit_timeout_s
        )
        _warm_up(session_factory.kw["bind"])
        return limiter
    raise ValueError(f"unknown RATE_LIMIT_BACKEND={settings.rate_limit_backend!r}")


def rate_limit(
    request: Request,
    response: Response,
    key: ApiKeyContext = Depends(require_api_key),
    db: Session = Depends(get_db),  # the request's own session (dependencies are cached)
) -> ApiKeyContext:
    limiter = request.app.state.limiter
    if isinstance(limiter, PostgresTokenBucketLimiter):
        # An API-key cache miss leaves this session holding a pooled connection; the limiter
        # needs another, so give this one back first (the session reconnects when used again).
        db.close()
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
