import threading

from moderation_api.db.models import ModelVersion, ReviewItem
from moderation_api.observability import GovernanceCollector
from tests.helpers_ops import ops_request


def _families(collector):
    return {f.name: f for f in collector.collect()}


def test_queue_depth_and_shadow_agreement(app, db, api_key, monkeypatch):
    monkeypatch.setattr(
        "moderation_api.services.governance.shadow_agreement", lambda db, v: (1200, 0.91)
    )
    for i in range(3):
        db.add(ops_request(f"req_g{i}"))
    db.flush()
    db.add(ReviewItem(id="rev_1", request_id="req_g0", reason="severe"))
    db.add(ReviewItem(id="rev_2", request_id="req_g1", reason="sampled"))
    db.add(ReviewItem(id="rev_3", request_id="req_g2", reason="severe", status="agreed"))
    db.add(
        ModelVersion(
            id="mv_s", detector="text", version="text-shadow-1", artifact_uri="x", status="shadow"
        )
    )
    db.commit()
    fams = _families(GovernanceCollector(app.state.session_factory, ttl_s=0))
    assert fams["review_queue_depth"].samples[0].value == 2
    (agree,) = fams["shadow_agreement_ratio"].samples
    assert agree.labels == {"model_version": "text-shadow-1"} and agree.value == 0.91
    assert fams["shadow_predictions_count"].samples[0].value == 1200


def test_values_are_cached(app, db, api_key):
    t = [0.0]
    c = GovernanceCollector(app.state.session_factory, ttl_s=30, clock=lambda: t[0])
    assert _families(c)["review_queue_depth"].samples[0].value == 0
    db.add(ops_request("req_c"))
    db.flush()
    db.add(ReviewItem(id="rev_c", request_id="req_c", reason="severe"))
    db.commit()
    t[0] = 10.0
    assert _families(c)["review_queue_depth"].samples[0].value == 0  # cached
    t[0] = 31.0
    assert _families(c)["review_queue_depth"].samples[0].value == 1


def test_database_error_does_not_break_scrape(app):
    def broken():
        raise RuntimeError("db down")

    fams = _families(GovernanceCollector(broken, ttl_s=0))
    assert fams["review_queue_depth"].samples == []


def test_failed_read_waits_for_the_ttl_before_retrying():
    t = [0.0]
    calls = []

    def broken():
        calls.append(1)
        raise RuntimeError("db down")

    c = GovernanceCollector(broken, ttl_s=30, clock=lambda: t[0])
    _families(c)
    t[0] = 10.0
    _families(c)
    assert len(calls) == 1
    t[0] = 31.0
    _families(c)
    assert len(calls) == 2


def test_concurrent_scrapes_do_not_stampede_the_database():
    entered, release = threading.Event(), threading.Event()
    opened = []

    class SlowSession:
        def __enter__(self):
            opened.append(1)
            entered.set()
            release.wait(timeout=5)
            raise RuntimeError("slow db gave up")

        def __exit__(self, *exc):
            return False

    c = GovernanceCollector(SlowSession, ttl_s=0)
    first = threading.Thread(target=c.collect)
    first.start()
    try:
        assert entered.wait(timeout=5)
        # The first refresh is still in flight: further scrapes return at once, no new session.
        for _ in range(5):
            assert _families(c)["review_queue_depth"].samples == []
        assert len(opened) == 1
    finally:
        release.set()
        first.join(timeout=5)
    assert not first.is_alive()


def test_gauges_on_metrics_endpoint(client):
    body = client.get("/metrics").text
    assert "# TYPE review_queue_depth gauge" in body
    assert "# TYPE shadow_agreement_ratio gauge" in body
