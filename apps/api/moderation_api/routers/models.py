from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from moderation_api.auth_console import require_admin
from moderation_api.db.models import ModelVersion, User
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.schemas.models import ModelVersionOut, PromoteIn, ShadowReportOut
from moderation_api.services.governance import (
    PromotionBlocked,
    PromotionConflict,
    promote,
    shadow_report,
)

router = APIRouter(prefix="/v1/models")


def _iso(dt) -> str | None:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


def to_out(mv: ModelVersion) -> ModelVersionOut:
    return ModelVersionOut(
        id=mv.id,
        detector=mv.detector,
        version=mv.version,
        artifact_uri=mv.artifact_uri,
        status=mv.status,
        metrics=mv.metrics or {},
        training_data_hash=mv.training_data_hash or "",
        created_at=_iso(mv.created_at),
        activated_at=_iso(mv.activated_at),
        retired_at=_iso(mv.retired_at),
    )


@router.get("", response_model=list[ModelVersionOut])
def list_models(
    detector: str | None = None,
    _user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[ModelVersionOut]:
    q = select(ModelVersion).order_by(ModelVersion.created_at.desc(), ModelVersion.version)
    if detector:
        q = q.where(ModelVersion.detector == detector)
    return [to_out(mv) for mv in db.scalars(q)]


@router.get("/{version}/shadow-report", response_model=ShadowReportOut)
def get_shadow_report(
    version: str, _user: User = Depends(require_admin), db: Session = Depends(get_db)
) -> ShadowReportOut:
    try:
        return ShadowReportOut(**shadow_report(db, version))
    except LookupError as e:
        raise ApiError(404, "not_found", f"model version {version} not found") from e


@router.post("/{version}/promote", response_model=ModelVersionOut)
def post_promote(
    version: str,
    body: PromoteIn,
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> ModelVersionOut:
    try:
        mv = promote(db, version, body.to, actor_id=user.id, note=body.note)
    except LookupError as e:
        raise ApiError(404, "not_found", f"model version {version} not found") from e
    except PromotionBlocked as e:
        db.rollback()
        raise ApiError(
            409, "promotion_blocked", "; ".join(e.reasons), extra={"reasons": e.reasons}
        ) from e
    except PromotionConflict as e:
        raise ApiError(409, "conflict", str(e)) from e
    return to_out(mv)
