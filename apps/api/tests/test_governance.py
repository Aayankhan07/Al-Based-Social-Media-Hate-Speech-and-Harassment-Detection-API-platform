from datetime import UTC, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from moderation_api.db.models import AuditLog, ModelVersion, ReviewItem
from moderation_api.services.governance import (
    PromotionBlocked,
    PromotionConflict,
    metric_regressions,
    percentile,
    promote,
    shadow_report,
    suite_failures,
)
from tests.helpers_governance import GOOD_METRICS, add_version, seed_shadow


def _status(db, version):
    return db.scalar(select(ModelVersion.status).where(ModelVersion.version == version))


def test_metric_regressions():
    active = {
        "overall": {"macro_f1": 0.80},
        "per_language": {"en": {"macro_f1": 0.78}, "ur": {"macro_f1": 0.85}},
    }
    cand = {"overall": {"macro_f1": 0.78}, "per_language": {"en": {"macro_f1": 0.75}}}
    assert metric_regressions(cand, active) == [
        "per_language.en.macro_f1 0.7500 is 3.0 points below active 0.7800",
        "per_language.ur.macro_f1 missing from candidate metrics",
    ]  # overall dropped exactly 2.0 points: allowed


def test_suite_failures():
    assert suite_failures(GOOD_METRICS, "text") == []
    assert suite_failures({}, "text") == [
        "robustness suite missing from metrics.json",
        "bias suite missing from metrics.json",
    ]
    bad = {**GOOD_METRICS, "robustness": {**GOOD_METRICS["robustness"], "passed": False}}
    assert suite_failures(bad, "text")[0].startswith("robustness suite failed")
    assert suite_failures({}, "image") == []


def test_percentile_nearest_rank():
    assert percentile([], 0.5) is None
    assert percentile(list(range(40, 50)), 0.95) == 49
    assert percentile(list(range(40, 50)), 0.5) == 44


def test_bootstrap_candidate_to_active(db):
    add_version(db, "t1")
    mv = promote(db, "t1", "active", actor_id="u_admin")
    assert mv.status == "active" and mv.activated_at is not None
    row = db.query(AuditLog).filter_by(subject="t1").one()
    assert row.action == "model.status_changed"
    assert row.detail["from"] == "candidate" and row.detail["checks"] == {"bootstrap": True}


def test_candidate_must_shadow_when_an_active_exists(db):
    add_version(db, "t1", "active")
    add_version(db, "t2")
    with pytest.raises(PromotionBlocked, match="shadow first"):
        promote(db, "t2", "active", actor_id="u")


def test_one_shadow_per_detector(db):
    add_version(db, "t1", "shadow")
    add_version(db, "t2")
    with pytest.raises(PromotionBlocked, match="already in shadow"):
        promote(db, "t2", "shadow", actor_id="u")
    add_version(db, "i1", detector="image")
    assert promote(db, "i1", "shadow", actor_id="u").status == "shadow"


def test_activation_needs_1000_shadow_predictions(db, api_key):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow")
    seed_shadow(db, "t2", n=999, agree=999)
    with pytest.raises(PromotionBlocked) as e:
        promote(db, "t2", "active", actor_id="u")
    assert e.value.reasons == ["999 shadow predictions; need at least 1000"]


def test_activation_retires_previous_active(db, api_key):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow")
    seed_shadow(db, "t2", n=1000, agree=900)
    mv = promote(db, "t2", "active", actor_id="u_admin")
    assert mv.status == "active" and _status(db, "t1") == "retired"
    details = {a.subject: a.detail for a in db.query(AuditLog)}
    assert details["t1"] == {"from": "active", "to": "retired", "replaced_by": "t2"}
    assert details["t2"]["checks"] == {"n_shadow": 1000, "agreement": 0.9, "override": False}


def test_low_agreement_needs_override_note(db, api_key):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow")
    seed_shadow(db, "t2", n=1000, agree=800)
    with pytest.raises(PromotionBlocked, match="override note"):
        promote(db, "t2", "active", actor_id="u")
    mv = promote(db, "t2", "active", actor_id="u", note="disagreements reviewed: sarcasm fixes")
    assert mv.status == "active"
    row = db.query(AuditLog).filter_by(subject="t2").one()
    assert row.detail["checks"]["override"] is True and row.detail["note"].startswith("disagree")


def test_whitespace_override_note_does_not_lift_the_gate(db, api_key):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow")
    seed_shadow(db, "t2", n=1000, agree=800)
    with pytest.raises(PromotionBlocked, match="override note"):
        promote(db, "t2", "active", actor_id="u", note="   \n ")


def test_racing_promotion_becomes_promotion_conflict(db, api_key, monkeypatch):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow")
    seed_shadow(db, "t2", n=1000, agree=950)

    def boom():
        raise IntegrityError("flush", {}, Exception("uq_one_active"))

    monkeypatch.setattr(db, "flush", boom)
    with pytest.raises(PromotionConflict):
        promote(db, "t2", "active", actor_id="u")
    monkeypatch.undo()
    assert _status(db, "t1") == "active" and _status(db, "t2") == "shadow"


def test_metric_regression_blocks_activation(db, api_key):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow", metrics={**GOOD_METRICS, "overall": {"macro_f1": 0.77}})
    seed_shadow(db, "t2", n=1000, agree=1000)
    with pytest.raises(PromotionBlocked, match="overall.macro_f1"):
        promote(db, "t2", "active", actor_id="u")
    assert _status(db, "t1") == "active"


def test_rollback_and_illegal_moves(db):
    add_version(db, "t0", "retired", activated=True)
    add_version(db, "t1", "active")
    add_version(db, "t9", "retired")
    with pytest.raises(PromotionBlocked, match="retired by promoting another"):
        promote(db, "t1", "retired", actor_id="u")
    with pytest.raises(PromotionBlocked, match="previously active"):
        promote(db, "t9", "active", actor_id="u")
    with pytest.raises(PromotionBlocked, match="cannot move retired to shadow"):
        promote(db, "t9", "shadow", actor_id="u")
    mv = promote(db, "t0", "active", actor_id="u")
    assert mv.status == "active" and mv.retired_at is None and _status(db, "t1") == "retired"
    with pytest.raises(LookupError):
        promote(db, "nope", "active", actor_id="u")


def test_shadow_report(db, api_key):
    add_version(db, "t2", "shadow")
    seed_shadow(db, "t2", n=10, agree=8)
    db.add(
        ReviewItem(
            id="rev_x",
            request_id="req_t2_9",
            reason="sampled",
            status="overturned",
            final_label="neutral",
            reviewed_at=datetime.now(UTC),
        )
    )
    db.commit()
    rep = shadow_report(db, "t2")
    assert rep["n_predictions"] == 10 and rep["agreement"] == 0.8
    assert rep["label_distribution"]["shadow"] == {
        "hate": 0.8,
        "offensive": 0.0,
        "harassment": 0.0,
        "neutral": 0.2,
    }
    assert rep["label_distribution"]["active"]["hate"] == 1.0
    assert rep["latency_ms"] == {
        "shadow_model_p50": 44,
        "shadow_model_p95": 49,
        "active_request_p50": 50,
        "active_request_p95": 50,
    }
    assert rep["review"] == {"n": 1, "shadow_accuracy": 1.0, "active_accuracy": 0.0}
    assert rep["min_predictions"] == 1000 and rep["min_agreement"] == 0.85
