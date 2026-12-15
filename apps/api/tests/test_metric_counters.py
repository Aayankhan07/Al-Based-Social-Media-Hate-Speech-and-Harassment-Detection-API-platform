import pytest

from moderation_api.db.models import ApiKey, ReviewItem
from moderation_api.detectors.base import DetectorInput
from tests.helpers_ops import sample

REASONS = ("low_confidence", "severe", "feedback", "sampled")


def test_label_counter_counts_logged_requests(client, auth):
    before = sample("moderation_label_total", {"endpoint": "text", "label": "hate"})
    r = client.post("/v1/moderate/text", json={"text": "you stubhate"}, headers=auth)
    assert r.status_code == 200
    assert sample("moderation_label_total", {"endpoint": "text", "label": "hate"}) == before + 1


def test_review_counter_matches_rows(client, auth, db):
    before = sum(sample("review_items_created_total", {"reason": r}) for r in REASONS)
    rows_before = db.query(ReviewItem).count()
    client.post("/v1/moderate/text", json={"text": "you stubhate"}, headers=auth)
    client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth)
    created = db.query(ReviewItem).count() - rows_before
    after = sum(sample("review_items_created_total", {"reason": r}) for r in REASONS)
    assert after - before == created


def test_detector_latency_and_errors(app):
    reg = app.state.registry
    n0 = sample("detector_latency_seconds_count", {"detector": "text"})
    reg.run("text", DetectorInput(text="hi", normalized_text="hi"), 5.0)
    assert sample("detector_latency_seconds_count", {"detector": "text"}) == n0 + 1

    class Boom:
        name, version = "text", "boom"

        def predict(self, inp):
            raise RuntimeError("boom")

    reg._detectors["text"] = Boom()
    e0 = sample("detector_errors_total", {"detector": "text"})
    with pytest.raises(RuntimeError):
        reg.run("text", DetectorInput(text="hi", normalized_text="hi"), 5.0)
    assert sample("detector_errors_total", {"detector": "text"}) == e0 + 1


def test_rate_limited_counter(client, auth, db):
    db.query(ApiKey).one().rate_limit_per_min = 1
    db.commit()
    before = sample("rate_limited_total")
    client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
    r = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
    assert r.status_code == 429
    assert sample("rate_limited_total") == before + 1
