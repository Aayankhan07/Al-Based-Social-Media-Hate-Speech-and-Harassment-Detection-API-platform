"""Shared builders for Phase 3 tests (review, governance, retention)."""

from datetime import UTC, datetime

from moderation_api.db.models import ModelVersion, RequestRecord, ShadowPrediction

SCORES = {"hate": 0.9, "offensive": 0.03, "harassment": 0.03, "neutral": 0.04}


def make_request(
    rid: str,
    *,
    label: str = "hate",
    api_key_id: str = "key_test",
    model_version: str = "text-active",
    input_text: str | None = "some text",
    created_at: datetime | None = None,
    latency_ms: int = 50,
    endpoint: str = "text",
) -> RequestRecord:
    row = RequestRecord(
        id=rid,
        api_key_id=api_key_id,
        endpoint=endpoint,
        model_version=model_version,
        language_requested="auto",
        language_detected="en",
        label=label,
        scores=SCORES,
        confidence=0.9,
        target_groups=[],
        policy_category="slur",
        severity="high",
        recommended_action="limit",
        needs_review=False,
        explanation={"method": "none", "spans": [], "regions": [], "normalized_text": input_text},
        input_hash="h",
        input_text=input_text,
        latency_ms=latency_ms,
    )
    if created_at is not None:
        row.created_at = created_at
    return row


def flag(client, auth, text: str = "you stubhate them") -> str:
    """Moderate a text the stub labels hate/critical, so it lands in the review queue."""
    r = client.post("/v1/moderate/text", json={"text": text}, headers=auth)
    assert r.status_code == 200, r.text
    return r.json()["request_id"]


GOOD_METRICS = {
    "overall": {"macro_f1": 0.80},
    "per_language": {"en": {"macro_f1": 0.78}, "ur": {"macro_f1": 0.85}},
    "robustness": {
        "passed": True,
        "mean_drop_points": 5.0,
        "max_drop_points": 12.0,
        "max_drop_attack": "leet",
    },
    "bias": {
        "templates": {
            "passed": True,
            "fpr_overall": 0.02,
            "max_group": "religion",
            "max_group_fpr": 0.08,
        }
    },
}


def add_version(
    db,
    version: str,
    status: str = "candidate",
    metrics: dict | None = None,
    detector: str = "text",
    activated: bool = False,
) -> None:
    db.add(
        ModelVersion(
            id=f"mv_{version}",
            detector=detector,
            version=version,
            artifact_uri=f"hf://example/{version}",
            metrics=GOOD_METRICS if metrics is None else metrics,
            status=status,
            activated_at=datetime.now(UTC) if activated or status == "active" else None,
        )
    )
    db.commit()


def seed_shadow(db, version: str, n: int, agree: int, active_label: str = "hate") -> None:
    """n live requests labelled `active_label`; the shadow model agrees on the first `agree`."""
    reqs = [make_request(f"req_{version}_{i}", label=active_label) for i in range(n)]
    db.add_all(reqs)
    db.flush()
    db.add_all(
        ShadowPrediction(
            id=f"shd_{version}_{i}",
            request_id=r.id,
            model_version=version,
            label=active_label if i < agree else "neutral",
            scores={},
            latency_ms=40 + i % 10,
        )
        for i, r in enumerate(reqs)
    )
    db.commit()
