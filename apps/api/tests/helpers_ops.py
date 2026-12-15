from datetime import datetime

from moderation_api.db.models import RequestRecord
from moderation_api.observability import PROCESS_REGISTRY


def sample(name: str, labels: dict | None = None) -> float:
    return PROCESS_REGISTRY.get_sample_value(name, labels or {}) or 0.0


def ops_request(
    rid: str,
    *,
    label: str = "hate",
    endpoint: str = "text",
    created_at: datetime | None = None,
    api_key_id: str = "key_test",
    model_version: str = "text-stub-0.0.1",
    input_text: str | None = "some text",
) -> RequestRecord:
    row = RequestRecord(
        id=rid,
        api_key_id=api_key_id,
        endpoint=endpoint,
        model_version=model_version,
        language_requested="auto",
        language_detected="en",
        label=label,
        scores={"hate": 0.9, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1},
        confidence=0.9,
        target_groups=[],
        policy_category="hate_speech",
        severity="high",
        recommended_action="remove",
        needs_review=False,
        explanation={"method": "none"},
        input_hash="h",
        input_text=input_text,
        latency_ms=5,
    )
    if created_at is not None:
        row.created_at = created_at
    return row
