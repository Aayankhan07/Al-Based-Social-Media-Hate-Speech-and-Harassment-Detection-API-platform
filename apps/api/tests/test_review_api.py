from datetime import UTC, datetime

from moderation_api.db.models import ApiKey, AuditLog, ModelVersion
from tests.helpers_governance import flag


def _queue(client, headers):
    r = client.get("/v1/review/queue", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["items"]


def _decide(client, headers, item_id, **body):
    return client.post(f"/v1/review/{item_id}/decision", json=body, headers=headers)


def test_developer_cannot_open_queue(client, console_headers):
    r = client.get("/v1/review/queue", headers=console_headers("u_dev", "developer"))
    assert r.status_code == 403 and r.json()["type"].endswith("/forbidden")


def test_queue_shows_flagged_item(client, auth, console_headers):
    rid = flag(client, auth)
    items = _queue(client, console_headers())
    assert len(items) == 1
    it = items[0]
    assert it["request_id"] == rid and it["reason"] == "severe" and it["stage"] == "first"
    assert it["input_text"] == "you stubhate them" and it["decision"]["label"] == "hate"
    assert it["model_version"] == "text-stub-0.0.1" and it["feedback"] is None
    assert it["explanation"]["spans"][0]["text"] == "stubhate"


def test_queue_limit_is_validated(client, console_headers):
    assert client.get("/v1/review/queue?limit=0", headers=console_headers()).status_code == 400


def test_agree_records_decision_and_audit(client, auth, console_headers, db):
    flag(client, auth)
    h = console_headers()
    item = _queue(client, h)[0]
    r = _decide(client, h, item["id"], action="agree")
    assert r.status_code == 200
    assert r.json()["status"] == "agreed" and r.json()["stage"] == "first"
    assert r.json()["final_label"] == "hate" and r.json()["final_target_groups"] == ["other"]
    assert _queue(client, h) == []
    row = db.query(AuditLog).filter_by(action="review.decided").one()
    assert row.subject == item["id"] and row.actor_id == "u_reviewer"
    assert row.detail == {
        "stage": "first",
        "action": "agree",
        "label": "hate",
        "target_groups": ["other"],
    }


def test_overturn_needs_label(client, auth, console_headers):
    flag(client, auth)
    h = console_headers()
    item = _queue(client, h)[0]
    assert _decide(client, h, item["id"], action="overturn").status_code == 400


def test_overturn_targets_only_for_hate(client, auth, console_headers):
    flag(client, auth, "stubhate one")
    flag(client, auth, "stubhate two")
    h = console_headers()
    a, b = _queue(client, h)
    r1 = _decide(client, h, a["id"], action="overturn", label="neutral", target_groups=["religion"])
    assert r1.json()["status"] == "overturned" and r1.json()["final_target_groups"] == []
    r2 = _decide(client, h, b["id"], action="overturn", label="hate", target_groups=["religion"])
    assert r2.json()["final_label"] == "hate" and r2.json()["final_target_groups"] == ["religion"]


def test_skip_and_unknown_item(client, auth, console_headers):
    flag(client, auth)
    h = console_headers()
    item = _queue(client, h)[0]
    assert _decide(client, h, item["id"], action="skip").json()["status"] == "skipped"
    assert _queue(client, h) == []
    assert _decide(client, h, "rev_nope", action="agree").status_code == 404


def test_second_review_is_blind_and_measured(client, auth, console_headers, monkeypatch):
    monkeypatch.setattr(
        "moderation_api.services.review.selected_for_second_review", lambda _id: True
    )
    flag(client, auth)
    a, b = console_headers("u_a"), console_headers("u_b")
    item = _queue(client, a)[0]
    assert _decide(client, a, item["id"], action="agree").status_code == 200
    assert _queue(client, a) == []  # the first reviewer never second-reviews their own item
    second = _queue(client, b)
    assert [s["id"] for s in second] == [item["id"]] and second[0]["stage"] == "second"
    r = _decide(client, b, item["id"], action="overturn", label="offensive")
    assert r.json()["stage"] == "second"
    assert r.json()["second_label"] == "offensive" and r.json()["final_label"] == "hate"
    assert _decide(client, console_headers("u_c"), item["id"], action="agree").status_code == 409
    s = client.get("/v1/review/stats", headers=a).json()
    assert s["kappa_n"] == 1 and s["kappa"] == 0.0 and s["awaiting_second"] == 0


def test_feedback_item_shows_the_developers_correction(client, auth, console_headers):
    rid = client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth).json()[
        "request_id"
    ]
    client.post(
        "/v1/feedback",
        json={"request_id": rid, "correct_label": "offensive", "note": "slur in context"},
        headers=auth,
    )
    it = _queue(client, console_headers())[0]
    assert it["reason"] == "feedback"
    assert it["feedback"] == {
        "correct_label": "offensive",
        "correct_target_groups": None,
        "note": "slur in context",
    }


def test_stats_and_retrain_counter(client, auth, console_headers, db):
    for i in range(3):
        flag(client, auth, f"stubhate {i}")
    h = console_headers()
    x, y, z = _queue(client, h)
    _decide(client, h, x["id"], action="agree")
    _decide(client, h, y["id"], action="overturn", label="neutral")
    _decide(client, h, z["id"], action="skip")
    s = client.get("/v1/review/stats", headers=h).json()
    assert (s["pending"], s["agreed"], s["overturned"], s["skipped"]) == (0, 1, 1, 1)
    assert s["reviewed_since_last_model"] == 2 and s["retrain_threshold"] == 300
    db.add(
        ModelVersion(
            id="mv_old",
            detector="text",
            version="text-old",
            artifact_uri="x",
            created_at=datetime(2000, 1, 1, tzinfo=UTC),
        )
    )
    db.commit()
    assert client.get("/v1/review/stats", headers=h).json()["reviewed_since_last_model"] == 2
    db.add(
        ModelVersion(
            id="mv_new",
            detector="text",
            version="text-new",
            artifact_uri="x",
            created_at=datetime(2999, 1, 1, tzinfo=UTC),
        )
    )
    db.commit()
    assert client.get("/v1/review/stats", headers=h).json()["reviewed_since_last_model"] == 0


def test_queue_hides_text_of_keys_without_stored_inputs(client, auth, console_headers, db):
    db.get(ApiKey, "key_test").store_inputs = False
    db.commit()
    flag(client, auth)
    assert _queue(client, console_headers())[0]["input_text"] is None


def test_second_stage_item_does_not_reveal_first_decision(
    client, auth, console_headers, monkeypatch
):
    monkeypatch.setattr(
        "moderation_api.services.review.selected_for_second_review", lambda _id: True
    )
    flag(client, auth)
    a, b = console_headers("u_a"), console_headers("u_b")
    item = _queue(client, a)[0]
    _decide(client, a, item["id"], action="overturn", label="neutral", note="private note")
    second = _queue(client, b)[0]
    assert second["stage"] == "second" and second["status"] == "pending"
    for leaked in ("first_label", "final_label", "reviewer_note", "reviewer_id"):
        assert leaked not in second
    assert "private note" not in str(second) and "overturned" not in str(second)


def test_retrain_counter_ignores_languages_the_export_drops(client, auth, console_headers, db):
    from moderation_api.db.models import RequestRecord

    for i in range(2):
        flag(client, auth, f"stubhate lang {i}")
    h = console_headers()
    x, y = _queue(client, h)[:2]
    _decide(client, h, x["id"], action="agree")
    _decide(client, h, y["id"], action="agree")
    db.query(RequestRecord).filter(RequestRecord.id == y["request_id"]).update(
        {"language_detected": "fr"}
    )
    db.commit()
    s = client.get("/v1/review/stats", headers=h).json()
    assert s["reviewed_since_last_model"] == 1
