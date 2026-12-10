import pytest
from sqlalchemy.exc import IntegrityError

from moderation_api.db.models import AuditLog, ModelVersion, ReviewItem, ShadowPrediction
from tests.helpers_governance import make_request


def test_shadow_prediction_and_audit_rows(db, api_key):
    db.add(make_request("req_1"))
    db.commit()
    db.add(
        ShadowPrediction(
            id="shd_1",
            request_id="req_1",
            model_version="text-b",
            label="neutral",
            scores={"neutral": 1.0},
            latency_ms=12,
        )
    )
    db.add(
        AuditLog(
            id="aud_1",
            actor_id="u_admin",
            action="model.status_changed",
            subject="text-b",
            detail={"from": "candidate", "to": "shadow"},
        )
    )
    db.commit()
    assert db.get(ShadowPrediction, "shd_1").created_at is not None
    assert db.get(AuditLog, "aud_1").detail["to"] == "shadow"


def test_second_review_flag_defaults_false(db, api_key):
    db.add(make_request("req_2"))
    db.add(ReviewItem(id="rev_1", request_id="req_2", reason="severe"))
    db.commit()
    assert db.get(ReviewItem, "rev_1").needs_second_review is False


def test_one_active_version_per_detector(db):
    db.add_all(
        [
            ModelVersion(
                id="mv_1", detector="text", version="t1", artifact_uri="x", status="active"
            ),
            ModelVersion(
                id="mv_2", detector="image", version="i1", artifact_uri="x", status="active"
            ),
            ModelVersion(
                id="mv_3", detector="text", version="t2", artifact_uri="x", status="retired"
            ),
        ]
    )
    db.commit()
    db.add(
        ModelVersion(id="mv_4", detector="text", version="t3", artifact_uri="x", status="active")
    )
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()
