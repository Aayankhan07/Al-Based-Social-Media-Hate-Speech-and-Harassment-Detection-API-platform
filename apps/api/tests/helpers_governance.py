"""Shared builders for Phase 3 tests (review, governance, retention)."""

from datetime import datetime

from moderation_api.db.models import RequestRecord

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
