import json

import pytest

from moderation_api.db.models import RequestRecord, ReviewItem


@pytest.fixture
def settings(settings):
    settings.thread_detector = "v1"
    return settings


def _msgs(*rows):
    return [
        {"id": f"m{i}", "author_id": a, "text": t, "reply_to": r, "timestamp": ts}
        for i, (a, t, r, ts) in enumerate(rows, start=1)
    ]


BULLY = _msgs(
    ("u1", "hello all", None, "2026-12-05T09:00:00Z"),
    ("u2", "you stubharass", "m1", "2026-12-05T09:01:00Z"),
    ("u2", "you stubharass", "m1", "2026-12-05T09:02:00Z"),
    ("u2", "you stubharass", "m1", "2026-12-05T09:03:00Z"),
    ("u3", "nice weather", "m1", None),
)
CALM = _msgs(("u1", "hello", None, None), ("u2", "hi there", "m1", None))


def _post(client, auth, messages, **extra):
    return client.post("/v1/moderate/thread", json={"messages": messages, **extra}, headers=auth)


def test_repeated_targeting_thread(client, auth, db):
    r = _post(client, auth, BULLY)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_version"] == "thread-v1+text-stub-0.0.1"
    t = body["thread"]
    assert t["pattern"] == "repeated_targeting"
    assert t["harassment_score"] >= 0.5
    assert (t["severity"], t["recommended_action"]) == ("high", "limit")
    assert t["offenders"][0] == {
        "author_id": "u2",
        "score": pytest.approx(0.999),
        "message_ids": ["m2", "m3", "m4"],
    }
    assert t["targets"][0]["author_id"] == "u1"
    assert {"source": "u2", "target": "u1"}.items() <= t["edges"][0].items()
    assert [m["id"] for m in body["messages"]] == ["m1", "m2", "m3", "m4", "m5"]
    assert body["messages"][1]["decision"]["label"] == "harassment"
    assert body["messages"][1]["language_detected"] == "en"
    row = db.get(RequestRecord, body["request_id"])
    assert (row.endpoint, row.label, row.language_detected) == ("thread", "harassment", "en")
    assert len(json.loads(row.input_text)) == 5
    assert row.explanation["method"] == "thread"


def test_calm_thread(client, auth):
    t = _post(client, auth, CALM).json()["thread"]
    assert t["pattern"] == "none"
    assert t["harassment_score"] < 0.5
    assert (t["severity"], t["recommended_action"]) == ("none", "allow")
    assert t["offenders"] == [] and t["targets"] == []


def test_display_names_resolve_mentions(client, auth):
    msgs = _msgs(
        ("u1", "hello", None, None), ("u3", "hi", None, None), ("u2", "@Ali stubharass", None, None)
    )
    r = _post(client, auth, msgs, context={"display_names": {"Ali": "u1"}})
    edges = {(e["source"], e["target"]) for e in r.json()["thread"]["edges"]}
    assert ("u2", "u1") in edges


def test_routed_thread_marks_every_message(client, auth, db, settings):
    settings.review_sample_rate = 1.0
    body = _post(client, auth, CALM).json()
    assert all(m["decision"]["needs_review"] for m in body["messages"])
    assert db.query(ReviewItem).filter_by(request_id=body["request_id"]).count() == 1


def test_errors(client, auth, settings):
    assert _post(client, auth, CALM[:1]).status_code == 400
    dup = [CALM[0], {**CALM[1], "id": "m1"}]
    assert _post(client, auth, dup).status_code == 400
    bad_reply = [CALM[0], {**CALM[1], "reply_to": "m9"}]
    assert _post(client, auth, bad_reply).status_code == 400
    bad_ts = [CALM[0], {**CALM[1], "timestamp": "yesterday"}]
    assert _post(client, auth, bad_ts).status_code == 400
    r = _post(client, auth, CALM, context={"display_names": ["u1"]})
    assert r.status_code == 400
    assert _post(client, auth, CALM, language="fr").status_code == 422
    assert client.post("/v1/moderate/thread", json={"messages": CALM}).status_code == 401
    settings.max_text_chars = 3
    assert _post(client, auth, CALM).status_code == 413
    settings.max_text_chars = 10000
    settings.max_thread_messages = 3
    r = _post(client, auth, BULLY[:4])
    assert r.status_code == 413
    assert r.json()["type"].endswith("payload_too_large")


def test_detector_missing_is_503(client, auth, app):
    app.state.registry._detectors.pop("thread")
    r = _post(client, auth, CALM)
    assert r.status_code == 503
    assert r.json()["type"].endswith("detector_unavailable")


def test_health_reports_thread(client):
    assert client.get("/health").json()["detectors"]["thread"] == "ok"
