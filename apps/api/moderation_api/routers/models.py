from fastapi import APIRouter, Depends, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from moderation_api.auth_console import require_admin
from moderation_api.db.models import ModelVersion, User
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.schemas.models import (
    ActiveModelOut,
    ActiveModelsOut,
    ModelVersionOut,
    PromoteIn,
    ShadowReportOut,
)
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


# DECISION: the public model card exposes only these metrics.json blocks; probes hold texts and
# artifact_uri / training_data_hash are internal (spec 02, Phase 7 note).
PUBLIC_METRIC_KEYS = (
    "version",
    "overall",
    "per_language",
    "per_dataset",
    "confusion",
    "latency_cpu_ms",
    "quantized",
    "robustness",
    "bias",
    "benchmark",
)
PUBLIC_BIAS_KEYS = ("templates", "jigsaw_bias")
# Dropped at any depth inside the whitelisted blocks: keys that hold text samples, local paths or
# commands (the evaluation writers put them next to the numbers).
PRIVATE_KEYS = frozenset(
    {
        "text",
        "texts",
        "items",
        "examples",
        "samples",
        "sample",
        "command",
        "manifests",
        "sessions_file",
        "path",
        "paths",
        "file",
        "artifact_uri",
        "training_data_hash",
        "data_hash",
    }
)


def _scrub(value):
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items() if k not in PRIVATE_KEYS}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


def public_metrics(metrics: dict) -> dict:
    if not isinstance(metrics, dict):
        return {}
    out = {k: metrics[k] for k in PUBLIC_METRIC_KEYS if k in metrics}
    if isinstance(out.get("bias"), dict):
        out["bias"] = {k: v for k, v in out["bias"].items() if k in PUBLIC_BIAS_KEYS}
    else:
        out.pop("bias", None)
    return _scrub(out)


@router.get("/active", response_model=ActiveModelsOut)
def active_models(response: Response, db: Session = Depends(get_db)) -> ActiveModelsOut:
    """Public model card data for the console /evaluation page (no authentication)."""
    rows = db.scalars(select(ModelVersion).where(ModelVersion.status == "active"))
    best = latest_per_detector(rows)
    response.headers["Cache-Control"] = "public, max-age=60"
    return ActiveModelsOut(
        models=[
            ActiveModelOut(
                detector=mv.detector,
                model_version=mv.version,
                activated_at=_iso(mv.activated_at),
                metrics=public_metrics(mv.metrics or {}),
            )
            for _, mv in sorted(best.items())
        ]
    )


def latest_per_detector(rows) -> dict[str, ModelVersion]:
    # One entry per detector (the DB allows one active row each; this keeps the output safe even
    # if that index is missing): the latest activation wins, a missing activated_at ranks last.
    best: dict[str, ModelVersion] = {}
    for mv in rows:
        cur = best.get(mv.detector)
        if cur is None or _rank(mv) > _rank(cur):
            best[mv.detector] = mv
    return best


def _rank(mv: ModelVersion) -> tuple[bool, str, str]:
    return (mv.activated_at is not None, _iso(mv.activated_at) or "", mv.version)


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
