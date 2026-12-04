import jwt
from fastapi import Depends, Request
from sqlalchemy.orm import Session

from moderation_api.db.models import User
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError


def require_console_user(request: Request, db: Session = Depends(get_db)) -> User:
    header = request.headers.get("authorization", "")
    token = header.removeprefix("Bearer ").strip()
    if not token or token.startswith("mk_"):
        raise ApiError(401, "unauthorized", "console session required")
    secret = request.app.state.settings.supabase_jwt_secret
    if not secret:
        raise ApiError(401, "unauthorized", "console sessions are not configured")
    try:
        claims = jwt.decode(token, secret, algorithms=["HS256"], audience="authenticated")
    except jwt.PyJWTError as e:
        raise ApiError(401, "unauthorized", "invalid session token") from e
    user = db.get(User, claims["sub"])
    if user is None:
        user = User(id=claims["sub"], email=claims.get("email", ""))
        db.add(user)
        db.commit()
    return user
