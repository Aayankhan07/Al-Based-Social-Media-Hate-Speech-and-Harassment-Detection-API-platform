from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.orm import Session

from moderation_api.auth import KeyPrefixCollision, issue_key
from moderation_api.auth_console import require_console_user
from moderation_api.db.models import ApiKey, User
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.ids import new_id
from moderation_api.schemas.keys import KeyCreate, KeyCreated, KeyOut, KeySettings
from moderation_api.services.audit import write_audit
from moderation_api.services.rules import word_key

router = APIRouter(prefix="/v1/keys")


def _iso(dt) -> str | None:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


def _key_out(r: ApiKey) -> KeyOut:
    return KeyOut(
        id=r.id,
        name=r.name,
        prefix=r.prefix,
        environment=r.environment,
        created_at=_iso(r.created_at),
        revoked_at=_iso(r.revoked_at),
        strictness=r.strictness,
        block_words=r.block_words,
        allow_words=r.allow_words,
    )


@router.post("", response_model=KeyCreated, status_code=201)
def create(
    body: KeyCreate,
    user: User = Depends(require_console_user),
    db: Session = Depends(get_db),
) -> KeyCreated:
    try:
        key, row = issue_key(
            db,
            body.environment,
            lambda prefix, digest: ApiKey(
                id=new_id("key"),
                user_id=user.id,
                name=body.name,
                environment=body.environment,
                prefix=prefix,
                key_hash=digest,
            ),
        )
    except KeyPrefixCollision:
        raise ApiError(
            503, "key_creation_failed", "Could not allocate a unique key prefix; retry"
        ) from None
    db.refresh(row)
    return KeyCreated(
        id=row.id, name=row.name, prefix=row.prefix, key=key, created_at=_iso(row.created_at)
    )


@router.get("", response_model=list[KeyOut])
def list_keys(user: User = Depends(require_console_user), db: Session = Depends(get_db)):
    rows = db.query(ApiKey).filter_by(user_id=user.id).order_by(ApiKey.created_at.desc()).all()
    return [_key_out(r) for r in rows]


@router.patch("/{key_id}", response_model=KeyOut)
def update_settings(
    key_id: str,
    body: KeySettings,
    request: Request,
    user: User = Depends(require_console_user),
    db: Session = Depends(get_db),
) -> KeyOut:
    row = db.get(ApiKey, key_id)
    if row is None or row.user_id != user.id or row.revoked_at is not None:
        raise ApiError(404, "not_found", "key not found")
    for name, value in body.model_dump(exclude_none=True).items():
        setattr(row, name, value)
    both = {word_key(w) for w in row.block_words} & {word_key(w) for w in row.allow_words}
    if both:
        db.rollback()
        raise ApiError(400, "validation_error", "a word cannot be both blocked and allowed")
    # DECISION: the audit log gets counts, not the words (they may be personal).
    write_audit(
        db,
        actor_id=user.id,
        action="key.settings_changed",
        subject=row.id,
        detail={
            "strictness": row.strictness,
            "block_words": len(row.block_words),
            "allow_words": len(row.allow_words),
        },
    )
    db.commit()
    request.app.state.key_cache.drop(row.prefix)
    return _key_out(row)


@router.delete("/{key_id}", status_code=204)
def revoke(
    key_id: str,
    request: Request,
    user: User = Depends(require_console_user),
    db: Session = Depends(get_db),
) -> Response:
    row = db.get(ApiKey, key_id)
    if row is None or row.user_id != user.id:
        raise ApiError(404, "not_found", "key not found")
    row.revoked_at = datetime.now(UTC)
    write_audit(
        db, actor_id=user.id, action="key.revoked", subject=row.id, detail={"prefix": row.prefix}
    )
    db.commit()
    request.app.state.key_cache.drop(row.prefix)
    return Response(status_code=204)
