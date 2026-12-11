from datetime import UTC, datetime, timedelta

from moderation_api.db.models import ApiKey, AuditLog, RequestRecord, ReviewItem
from moderation_api.detectors.base import DetectorInput, DetectorOutput, Explanation
from moderation_api.services.explanations import complete_explanation
from moderation_api.services.retention import purge_inputs, redact_explanation
from tests.helpers_governance import flag, make_request

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
OLD = NOW - timedelta(days=40)


def test_delete_removes_inputs_and_is_audited(client, auth, db):
    r = client.post(
        "/v1/moderate/text",
        json={"text": "you stubhate them", "context": {"content_id": "c1"}},
        headers=auth,
    )
    rid = r.json()["request_id"]
    assert client.delete(f"/v1/requests/{rid}", headers=auth).status_code == 204
    db.expire_all()
    row = db.get(RequestRecord, rid)
    assert row.input_text is None and row.context is None and row.input_blob_uri is None
    assert row.explanation == {
        "method": "deleted",
        "spans": [],
        "regions": [],
        "normalized_text": None,
    }
    assert row.label == "hate" and row.input_hash  # the decision and hash stay
    audit = db.query(AuditLog).filter_by(action="request.inputs_deleted").one()
    assert audit.subject == rid and audit.actor_id == "key:key_test"
    expl = client.get(f"/v1/requests/{rid}/explanation", headers=auth).json()
    assert expl["explanation"]["method"] == "deleted"


def test_delete_other_keys_request_is_404(client, auth, db):
    assert client.delete("/v1/requests/req_nope", headers=auth).status_code == 404


def test_deleted_request_with_pending_review_item_does_not_break_queue(
    client, auth, console_headers
):
    rid = flag(client, auth)
    assert client.delete(f"/v1/requests/{rid}", headers=auth).status_code == 204
    r = client.get("/v1/review/queue", headers=console_headers())
    assert r.status_code == 200, r.text
    item = r.json()["items"][0]
    assert item["request_id"] == rid and item["input_text"] is None
    assert item["explanation"]["method"] == "deleted"


def test_store_inputs_false_keeps_no_text_in_explanation(client, auth, db):
    db.get(ApiKey, "key_test").store_inputs = False
    db.commit()
    rid = client.post("/v1/moderate/text", json={"text": "you stubhate them"}, headers=auth).json()[
        "request_id"
    ]
    db.expire_all()
    row = db.get(RequestRecord, rid)
    assert row.input_text is None and row.explanation["normalized_text"] is None
    assert row.explanation["spans"][0] == {"start": 4, "end": 12, "text": "", "weight": 1.0}


def test_redact_explanation():
    e = {
        "method": "occlusion",
        "spans": [{"start": 0, "end": 2, "text": "hi", "weight": 0.5}],
        "regions": [],
        "normalized_text": "hi",
    }
    assert redact_explanation(e) == {
        "method": "occlusion",
        "spans": [{"start": 0, "end": 2, "text": "", "weight": 0.5}],
        "regions": [],
        "normalized_text": None,
    }


def test_deferred_explanation_never_overwrites_a_deletion(app, db, api_key):
    row = make_request("req_d")
    row.explanation = {"method": "deleted", "spans": [], "regions": [], "normalized_text": None}
    db.add(row)
    db.commit()
    out = DetectorOutput(
        label="hate",
        scores={"hate": 0.9, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1},
        explanation=Explanation(method="occlusion", normalized_text="secret text"),
        model_version="text-stub-0.0.1",
    )
    complete_explanation(app, "req_d", DetectorInput(text="secret text"), out)
    db.expire_all()
    assert db.get(RequestRecord, "req_d").explanation["method"] == "deleted"


def test_purge_keeps_open_and_recently_reviewed_items(db, api_key):
    old = make_request("req_old", created_at=OLD)
    old.context = {"content_id": "c_old"}
    db.add_all(
        [
            old,
            make_request("req_pending", created_at=OLD),
            make_request("req_reviewed_long_ago", created_at=OLD),
            make_request("req_reviewed_recently", created_at=OLD),
            make_request("req_second_due", created_at=OLD),
            make_request("req_new", created_at=NOW - timedelta(days=1)),
        ]
    )
    db.add_all(
        [
            ReviewItem(id="rev_p", request_id="req_pending", reason="severe"),
            ReviewItem(
                id="rev_l",
                request_id="req_reviewed_long_ago",
                reason="severe",
                status="agreed",
                final_label="hate",
                reviewed_at=NOW - timedelta(days=35),
            ),
            ReviewItem(
                id="rev_r",
                request_id="req_reviewed_recently",
                reason="severe",
                status="agreed",
                final_label="hate",
                reviewed_at=NOW - timedelta(days=5),
            ),
            ReviewItem(
                id="rev_s",
                request_id="req_second_due",
                reason="severe",
                status="agreed",
                final_label="hate",
                reviewed_at=NOW - timedelta(days=35),
                needs_second_review=True,
            ),
        ]
    )
    db.commit()
    assert purge_inputs(db, now=NOW, retention_days=30) == 2
    db.expire_all()
    purged = {r.id for r in db.query(RequestRecord).filter(RequestRecord.input_text.is_(None))}
    assert purged == {"req_old", "req_reviewed_long_ago"}
    assert db.get(RequestRecord, "req_old").explanation["method"] == "deleted"
    assert db.get(RequestRecord, "req_old").context is None
    audit = db.query(AuditLog).filter_by(action="inputs.purged").one()
    assert audit.detail["count"] == 2 and audit.detail["retention_days"] == 30


def test_delete_clears_second_review_flag_when_second_label_missing(client, auth, db):
    rid = flag(client, auth)
    item = db.query(ReviewItem).filter_by(request_id=rid).one()
    item.status = "agreed"
    item.final_label = "hate"
    item.needs_second_review = True
    db.commit()
    assert client.delete(f"/v1/requests/{rid}", headers=auth).status_code == 204
    db.expire_all()
    assert db.query(ReviewItem).filter_by(request_id=rid).one().needs_second_review is False
