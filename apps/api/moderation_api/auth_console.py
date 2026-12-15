from functools import lru_cache

import jwt
from fastapi import Depends, Request
from sqlalchemy.orm import Session

from moderation_api.db.models import User
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError

ASYMMETRIC_ALGS = ["ES256", "RS256"]


@lru_cache
def _jwks_client(supabase_url: str) -> jwt.PyJWKClient:
    # PyJWKClient caches the fetched keys and refetches when it sees an unknown kid.
    return jwt.PyJWKClient(f"{supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json")


def _verify(token: str, settings) -> dict:
    """Supabase signs sessions either with the legacy HS256 secret or with the project's
    asymmetric signing keys (ES256/RS256, published as JWKS). Accept whichever is configured."""
    try:
        alg = jwt.get_unverified_header(token).get("alg")
    except jwt.PyJWTError as e:
        raise ApiError(401, "unauthorized", "invalid session token") from e
    if alg == "HS256":
        if not settings.supabase_jwt_secret:
            raise ApiError(401, "unauthorized", "console sessions are not configured")
        key, algorithms = settings.supabase_jwt_secret, ["HS256"]
    elif alg in ASYMMETRIC_ALGS:
        if not settings.supabase_url:
            raise ApiError(401, "unauthorized", "console sessions are not configured")
        try:
            key = _jwks_client(settings.supabase_url).get_signing_key_from_jwt(token).key
        except jwt.PyJWTError as e:
            raise ApiError(401, "unauthorized", "invalid session token") from e
        algorithms = ASYMMETRIC_ALGS
    else:
        raise ApiError(401, "unauthorized", "invalid session token")
    try:
        return jwt.decode(token, key, algorithms=algorithms, audience="authenticated")
    except jwt.PyJWTError as e:
        raise ApiError(401, "unauthorized", "invalid session token") from e


def require_console_user(request: Request, db: Session = Depends(get_db)) -> User:
    header = request.headers.get("authorization", "")
    token = header.removeprefix("Bearer ").strip()
    if not token or token.startswith("mk_"):
        raise ApiError(401, "unauthorized", "console session required")
    claims = _verify(token, request.app.state.settings)
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub:
        raise ApiError(401, "unauthorized", "invalid session token")
    user = db.get(User, sub)
    if user is None:
        user = User(id=sub, email=claims.get("email", ""))
        db.add(user)
        db.commit()
    return user


# DECISION: roles are ranked; an admin can do everything a reviewer can.
ROLE_RANK = {"developer": 0, "reviewer": 1, "admin": 2}


def require_role(role: str):
    """Console dependency: the signed-in user must hold `role` or a higher one."""
    needed = ROLE_RANK[role]

    def _dependency(user: User = Depends(require_console_user)) -> User:
        if ROLE_RANK.get(user.role, 0) < needed:
            raise ApiError(403, "forbidden", f"requires the {role} role")
        return user

    return _dependency


require_reviewer = require_role("reviewer")
require_admin = require_role("admin")
