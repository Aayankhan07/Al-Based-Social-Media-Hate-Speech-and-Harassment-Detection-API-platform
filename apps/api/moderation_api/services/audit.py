from sqlalchemy.orm import Session

from moderation_api.db.models import AuditLog
from moderation_api.ids import new_id


def write_audit(
    db: Session, *, actor_id: str, action: str, subject: str, detail: dict | None = None
) -> None:
    """Stage an audit row in the caller's transaction; the caller commits (spec 09)."""
    db.add(
        AuditLog(
            id=new_id("aud"), actor_id=actor_id, action=action, subject=subject, detail=detail or {}
        )
    )
