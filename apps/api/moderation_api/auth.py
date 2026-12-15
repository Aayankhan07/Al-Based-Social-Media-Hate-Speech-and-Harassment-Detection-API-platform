import hashlib
import hmac
import secrets
import string
import threading
import time
from dataclasses import dataclass

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from moderation_api.db.models import ApiKey
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.logs import log_fields

_ALPHABET = string.ascii_letters + string.digits
PREFIX_LEN = 11


def generate_key(environment: str) -> tuple[str, str, str]:
    if environment not in ("live", "test"):
        raise ValueError("environment must be live or test")
    secret = "".join(secrets.choice(_ALPHABET) for _ in range(32))
    key = f"mk_{environment}_{secret}"
    return key, key[:PREFIX_LEN], hash_key(key)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass(frozen=True)
class ApiKeyContext:
    id: str
    prefix: str
    rate_limit_per_min: int
    store_inputs: bool


class KeyCache:
    """Valid, unrevoked keys by prefix, so repeat requests skip the database lookup."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[str, ApiKeyContext, float]] = {}
        self._lock = threading.Lock()

    def get(self, prefix: str) -> tuple[str, ApiKeyContext] | None:
        with self._lock:
            item = self._items.get(prefix)
        if item is None or item[2] < time.monotonic():
            return None
        return item[0], item[1]

    def put(self, key_hash: str, ctx: ApiKeyContext, ttl: float) -> None:
        with self._lock:
            self._items[ctx.prefix] = (key_hash, ctx, time.monotonic() + ttl)

    def drop(self, prefix: str) -> None:
        with self._lock:
            self._items.pop(prefix, None)


def _seen(ctx: ApiKeyContext) -> ApiKeyContext:
    log_fields()["key_prefix"] = ctx.prefix
    return ctx


def require_api_key(request: Request, db: Session = Depends(get_db)) -> ApiKeyContext:
    header = request.headers.get("authorization", "")
    if not header.startswith("Bearer mk_"):
        raise ApiError(401, "unauthorized", "Authorization: Bearer <api key> required")
    key = header.removeprefix("Bearer ").strip()
    digest = hash_key(key)
    cache: KeyCache = request.app.state.key_cache
    ttl = request.app.state.settings.api_key_cache_seconds
    hit = cache.get(key[:PREFIX_LEN]) if ttl > 0 else None
    if hit is not None and hmac.compare_digest(hit[0], digest):
        return _seen(hit[1])
    row = db.query(ApiKey).filter(ApiKey.prefix == key[:PREFIX_LEN]).one_or_none()
    if row is None or not hmac.compare_digest(row.key_hash, digest):
        raise ApiError(401, "unauthorized", "Invalid API key")
    if row.revoked_at is not None:
        raise ApiError(401, "key_revoked", "This API key has been revoked")
    ctx = ApiKeyContext(row.id, row.prefix, row.rate_limit_per_min, row.store_inputs)
    if ttl > 0:
        cache.put(row.key_hash, ctx, ttl)
    return _seen(ctx)
