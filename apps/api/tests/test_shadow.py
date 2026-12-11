import pytest

from moderation_api.db.models import ShadowPrediction


@pytest.fixture
def settings(settings):
    settings.shadow_text_detector = "stub"
    return settings


def test_live_request_is_also_scored_by_the_shadow(client, auth, db):
    r = client.post("/v1/moderate/text", json={"text": "you stubhate them"}, headers=auth)
    assert r.status_code == 200 and r.json()["model_version"] == "text-stub-0.0.1"
    row = db.query(ShadowPrediction).one()
    assert row.request_id == r.json()["request_id"]
    assert row.model_version == "text-stub-shadow-0.0.2" and row.label == "hate"
    assert row.latency_ms >= 0 and abs(sum(row.scores.values()) - 1.0) < 0.01


def test_shadow_failure_does_not_touch_the_response(client, auth, db, app, monkeypatch):
    def boom(_inp):
        raise RuntimeError("shadow down")

    monkeypatch.setattr(app.state.registry.shadow("text"), "predict", boom)
    r = client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth)
    assert r.status_code == 200 and db.query(ShadowPrediction).count() == 0


def test_registry_reports_versions(app):
    assert app.state.registry.versions() == {"text": "text-stub-0.0.1"}
    assert app.state.registry.shadow_versions() == {"text": "text-stub-shadow-0.0.2"}
