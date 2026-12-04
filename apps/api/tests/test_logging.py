from moderation_api.db.models import RequestRecord, ReviewItem
from moderation_api.services.logging import sample_hit


def test_request_row_written(client, auth, db):
    r = client.post(
        "/v1/moderate/text", json={"text": "hello", "context": {"platform": "yt"}}, headers=auth
    )
    rid = r.json()["request_id"]
    row = db.get(RequestRecord, rid)
    assert row.endpoint == "text" and row.label == "neutral"
    assert row.input_text == "hello" and len(row.input_hash) == 64
    assert row.context == {"platform": "yt"}
    assert row.needs_review == r.json()["decision"]["needs_review"]
    assert db.query(ReviewItem).count() == 0


def test_store_inputs_false_hides_text(client, auth, db):
    from moderation_api.db.models import ApiKey

    k = db.query(ApiKey).one()
    k.store_inputs = False
    db.commit()
    rid = client.post("/v1/moderate/text", json={"text": "secret"}, headers=auth).json()[
        "request_id"
    ]
    row = db.get(RequestRecord, rid)
    assert row.input_text is None and row.input_hash


def test_review_item_for_severe(client, auth, db):
    rid = client.post("/v1/moderate/text", json={"text": "stubhate"}, headers=auth).json()[
        "request_id"
    ]
    item = db.query(ReviewItem).filter_by(request_id=rid).one()
    assert item.reason == "severe" and item.status == "pending"


def test_sample_hit_deterministic():
    assert sample_hit("req_A", 1.0) and not sample_hit("req_A", 0.0)
    assert sample_hit("req_A", 0.5) == sample_hit("req_A", 0.5)
