"""Model versions: promotion rules, the shadow report and start-up checks (spec 09)."""

import math
from collections import Counter
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from moderation_api.db.models import ModelVersion, RequestRecord, ReviewItem, ShadowPrediction
from moderation_api.detectors.base import LABELS
from moderation_api.services.audit import write_audit
from moderation_api.services.review import DECIDED

MIN_SHADOW_PREDICTIONS = 1000
MIN_AGREEMENT = 0.85
# DECISION: "2 points" on F1 values stored as fractions (0-1) = 0.02.
MAX_METRIC_DROP = 0.02
TARGET_STATUSES = ("shadow", "active", "retired")


class PromotionBlocked(Exception):
    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class PromotionConflict(Exception):
    """A concurrent promotion took the one-active (or one-shadow) slot first."""


def _f1_values(m: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    overall = m.get("overall")
    if isinstance(overall, dict) and "macro_f1" in overall:
        out["overall.macro_f1"] = float(overall["macro_f1"])
    for group in ("per_language", "per_dataset"):
        for key, block in (m.get(group) or {}).items():
            if isinstance(block, dict) and "macro_f1" in block:
                out[f"{group}.{key}.macro_f1"] = float(block["macro_f1"])
    return out


def metric_regressions(
    candidate: dict, active: dict, max_drop: float = MAX_METRIC_DROP
) -> list[str]:
    # DECISION: "no metric worse by more than 2 points" covers every macro_f1 at overall,
    # per_language and per_dataset level of the active version; a missing one counts as worse.
    cand, act = _f1_values(candidate), _f1_values(active)
    out = []
    for key in sorted(act):
        if key not in cand:
            out.append(f"{key} missing from candidate metrics")
        elif act[key] - cand[key] > max_drop + 1e-9:
            drop = (act[key] - cand[key]) * 100
            out.append(f"{key} {cand[key]:.4f} is {drop:.1f} points below active {act[key]:.4f}")
    return out


def suite_failures(metrics: dict, detector: str) -> list[str]:
    # DECISION: the robustness and bias suites (spec 08) exist for the text detector only.
    if detector != "text":
        return []
    out = []
    rob = metrics.get("robustness")
    if not isinstance(rob, dict):
        out.append("robustness suite missing from metrics.json")
    elif not rob.get("passed"):
        out.append(
            f"robustness suite failed (mean drop {rob.get('mean_drop_points')}, "
            f"worst {rob.get('max_drop_attack')} {rob.get('max_drop_points')})"
        )
    tpl = (metrics.get("bias") or {}).get("templates")
    if not isinstance(tpl, dict):
        out.append("bias suite missing from metrics.json")
    elif not tpl.get("passed"):
        out.append(
            f"bias suite failed (FPR {tpl.get('fpr_overall')}, "
            f"worst group {tpl.get('max_group')} {tpl.get('max_group_fpr')})"
        )
    return out


def percentile(values: list[int], q: float) -> int | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def get_version(db: Session, version: str) -> ModelVersion:
    mv = db.scalar(select(ModelVersion).where(ModelVersion.version == version))
    if mv is None:
        raise LookupError(version)
    return mv


def shadow_agreement(db: Session, version: str) -> tuple[int, float | None]:
    n = db.scalar(
        select(func.count())
        .select_from(ShadowPrediction)
        .where(ShadowPrediction.model_version == version)
    )
    agree = db.scalar(
        select(func.count())
        .select_from(ShadowPrediction)
        .join(RequestRecord, RequestRecord.id == ShadowPrediction.request_id)
        .where(ShadowPrediction.model_version == version)
        .where(ShadowPrediction.label == RequestRecord.label)
    )
    return n or 0, (agree / n if n else None)


def _distribution(labels: list[str]) -> dict[str, float]:
    c = Counter(labels)
    return {lbl: round(c[lbl] / len(labels), 4) if labels else 0.0 for lbl in LABELS}


def _accuracy(pairs: list[tuple[str, str]]) -> float | None:
    return round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else None


def shadow_report(db: Session, version: str) -> dict:
    mv = get_version(db, version)
    rows = db.execute(
        select(
            ShadowPrediction.label,
            ShadowPrediction.latency_ms,
            RequestRecord.label,
            RequestRecord.latency_ms,
            ReviewItem.status,
            ReviewItem.final_label,
        )
        .join(RequestRecord, RequestRecord.id == ShadowPrediction.request_id)
        .outerjoin(ReviewItem, ReviewItem.request_id == ShadowPrediction.request_id)
        .where(ShadowPrediction.model_version == version)
    ).all()
    n, agreement = shadow_agreement(db, version)
    reviewed = [r for r in rows if r[4] in DECIDED and r[5]]
    return {
        "version": mv.version,
        "detector": mv.detector,
        "status": mv.status,
        "n_predictions": n,
        "agreement": None if agreement is None else round(agreement, 4),
        "label_distribution": {
            "shadow": _distribution([r[0] for r in rows]),
            "active": _distribution([r[2] for r in rows]),
        },
        # DECISION: shadow time is the model call alone; active time is the whole request.
        "latency_ms": {
            "shadow_model_p50": percentile([r[1] for r in rows], 0.5),
            "shadow_model_p95": percentile([r[1] for r in rows], 0.95),
            "active_request_p50": percentile([r[3] for r in rows], 0.5),
            "active_request_p95": percentile([r[3] for r in rows], 0.95),
        },
        "review": {
            "n": len(reviewed),
            "shadow_accuracy": _accuracy([(r[0], r[5]) for r in reviewed]),
            "active_accuracy": _accuracy([(r[2], r[5]) for r in reviewed]),
        },
        "min_predictions": MIN_SHADOW_PREDICTIONS,
        "min_agreement": MIN_AGREEMENT,
    }


def _activation_checks(
    db: Session, mv: ModelVersion, active: ModelVersion | None, note: str | None
) -> dict:
    n, agreement = shadow_agreement(db, mv.version)
    reasons = []
    if n < MIN_SHADOW_PREDICTIONS:
        reasons.append(f"{n} shadow predictions; need at least {MIN_SHADOW_PREDICTIONS}")
    low = agreement is None or agreement < MIN_AGREEMENT
    if low and not (note and note.strip()):
        shown = "n/a" if agreement is None else f"{agreement:.1%}"
        reasons.append(
            f"agreement with active {shown} is below {MIN_AGREEMENT:.0%}; "
            "give an override note to proceed"
        )
    if active is not None:
        reasons += metric_regressions(mv.metrics or {}, active.metrics or {})
    reasons += suite_failures(mv.metrics or {}, mv.detector)
    if reasons:
        raise PromotionBlocked(reasons)
    return {
        "n_shadow": n,
        "agreement": None if agreement is None else round(agreement, 4),
        "override": bool(low and note and note.strip()),
    }


def promote(
    db: Session, version: str, to: str, *, actor_id: str, note: str | None = None
) -> ModelVersion:
    note = (note or "").strip() or None  # a blank note is no note (it must not lift the gate)
    if to not in TARGET_STATUSES:
        raise PromotionBlocked([f"unknown target status {to!r}"])
    mv = get_version(db, version)
    frm = mv.status
    active = db.scalar(
        select(ModelVersion).where(
            ModelVersion.detector == mv.detector, ModelVersion.status == "active"
        )
    )
    checks: dict = {}
    if (frm, to) == ("candidate", "shadow"):
        other = db.scalar(
            select(ModelVersion.version).where(
                ModelVersion.detector == mv.detector, ModelVersion.status == "shadow"
            )
        )
        if other:
            raise PromotionBlocked(
                [f"{other} is already in shadow for {mv.detector}; retire it first"]
            )
    elif (frm, to) == ("candidate", "active"):
        if active is not None:
            raise PromotionBlocked(["a candidate must run in shadow first"])
        # DECISION: the first version of a detector has nothing to shadow against (bootstrap).
        checks = {"bootstrap": True}
    elif (frm, to) == ("shadow", "active"):
        checks = _activation_checks(db, mv, active, note)
    elif (frm, to) == ("retired", "active"):
        if mv.activated_at is None:
            raise PromotionBlocked(["only a previously active version can be rolled back to"])
        checks = {"rollback": True}
    elif to == "retired" and frm in ("candidate", "shadow"):
        pass
    elif (frm, to) == ("active", "retired"):
        raise PromotionBlocked(
            ["the active version is retired by promoting another version to active"]
        )
    else:
        raise PromotionBlocked([f"cannot move {frm} to {to}"])

    try:
        now = datetime.now(UTC)
        if to == "active":
            if active is not None:
                active.status, active.retired_at = "retired", now
                write_audit(
                    db,
                    actor_id=actor_id,
                    action="model.status_changed",
                    subject=active.version,
                    detail={"from": "active", "to": "retired", "replaced_by": mv.version},
                )
                db.flush()  # free the one-active index slot before taking it
            mv.activated_at, mv.retired_at = now, None
        elif to == "retired":
            mv.retired_at = now
        mv.status = to
        write_audit(
            db,
            actor_id=actor_id,
            action="model.status_changed",
            subject=mv.version,
            detail={"from": frm, "to": to, "note": note, "checks": checks},
        )
        db.commit()
    except IntegrityError as e:
        db.rollback()
        raise PromotionConflict("another promotion changed this detector; retry") from e
    return mv


def version_problems(db: Session, loaded: dict[str, str], shadows: dict[str, str]) -> list[str]:
    """Why the loaded artifacts do not match model_versions (empty when they do)."""
    out = []
    for name, version in sorted(loaded.items()):
        row = db.scalar(
            select(ModelVersion).where(
                ModelVersion.detector == name, ModelVersion.status == "active"
            )
        )
        if row is None:
            out.append(f"no active {name} version in model_versions (loaded {version})")
        elif row.version != version:
            out.append(f"loaded {name} artifact {version} is not the active version {row.version}")
    for name, version in sorted(shadows.items()):
        row = db.scalar(select(ModelVersion).where(ModelVersion.version == version))
        if row is None or row.detector != name or row.status != "shadow":
            out.append(f"shadow {name} artifact {version} is not a {name} version in shadow status")
    return out
