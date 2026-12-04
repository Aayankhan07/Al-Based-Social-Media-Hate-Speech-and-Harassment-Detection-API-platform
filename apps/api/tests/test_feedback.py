def test_feedback_accepted(client, auth, db):
    rid = client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth).json()["request_id"]
    r = client.post(
        "/v1/feedback",
        json={"request_id": rid, "correct_label": "offensive", "note": "sarcasm"},
        headers=auth,
    )
    assert r.status_code == 202 and r.json()["feedback_id"].startswith("fb_")
    from moderation_api.db.models import Feedback, ReviewItem

    assert db.query(Feedback).one().correct_label == "offensive"
    assert db.query(ReviewItem).filter_by(request_id=rid).one().reason == "feedback"


def test_feedback_unknown_request_404(client, auth):
    r = client.post(
        "/v1/feedback", json={"request_id": "req_nope", "correct_label": "hate"}, headers=auth
    )
    assert r.status_code == 404 and r.json()["type"].endswith("/not_found")


def test_feedback_bad_label_400(client, auth):
    r = client.post(
        "/v1/feedback", json={"request_id": "req_x", "correct_label": "spam"}, headers=auth
    )
    assert r.status_code == 400
