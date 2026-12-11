from fastapi import APIRouter, Depends

from moderation_api.auth_console import require_console_user
from moderation_api.db.models import User
from moderation_api.schemas.me import MeOut

router = APIRouter(prefix="/v1")


@router.get("/me", response_model=MeOut)
def me(user: User = Depends(require_console_user)) -> MeOut:
    return MeOut(id=user.id, email=user.email, role=user.role)
