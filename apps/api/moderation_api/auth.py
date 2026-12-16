import hashlib
import hmac
import secrets
import string
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Depends, Request
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from moderation_api.db.models import ApiKey
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.logs import log_fields
from moderation_api.services.rules import KeyRules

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


class KeyPrefixCollision(Exception):
    """Every attempt drew a lookup prefix that another key already has."""


def issue_key(
    db: Session, environment: str, build_row: Callable[[str, str], ApiKey], attempts: int = 5
) -> tuple[str, ApiKey]:
    """Create a key and store its row. The lookup prefix is unique but has only 3 random
    characters after `mk_<env>_`, so a collision is possible: draw a new key and try again."""
    for _ in range(attempts):
        key, prefix, digest = generate_key(environment)
        if db.query(ApiKey.id).filter(ApiKey.prefix == prefix).first() is not None:
            continue
        row = build_row(prefix, digest)
        db.add(row)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            # A concurrent request took the prefix between the check and the insert; any other
            # integrity error (for example an unknown user) is not ours to retry.
            if db.query(ApiKey.id).filter(ApiKey.prefix == prefix).first() is None:
                raise
            continue
        return key, row
    raise KeyPrefixCollision()


@dataclass(frozen=True)
class ApiKeyContext:
    id: str
    prefix: str
    rate_limit_per_min: int
    store_inputs: bool
    rules: KeyRules = KeyRules()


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
    rules = KeyRules(row.strictness, tuple(row.block_words), tuple(row.allow_words))
    ctx = ApiKeyContext(row.id, row.prefix, row.rate_limit_per_min, row.store_inputs, rules)
    if ttl > 0:
        cache.put(row.key_hash, ctx, ttl)
    return _seen(ctx)
