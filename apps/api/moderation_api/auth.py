import hashlib
import hmac
import secrets
import string
from dataclasses import dataclass

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from moderation_api.db.models import ApiKey
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError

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


def require_api_key(request: Request, db: Session = Depends(get_db)) -> ApiKeyContext:
    header = request.headers.get("authorization", "")
    if not header.startswith("Bearer mk_"):
        raise ApiError(401, "unauthorized", "Authorization: Bearer <api key> required")
    key = header.removeprefix("Bearer ").strip()
    row = db.query(ApiKey).filter(ApiKey.prefix == key[:PREFIX_LEN]).one_or_none()
    if row is None or not hmac.compare_digest(row.key_hash, hash_key(key)):
        raise ApiError(401, "unauthorized", "Invalid API key")
    if row.revoked_at is not None:
        raise ApiError(401, "key_revoked", "This API key has been revoked")
    return ApiKeyContext(row.id, row.prefix, row.rate_limit_per_min, row.store_inputs)
