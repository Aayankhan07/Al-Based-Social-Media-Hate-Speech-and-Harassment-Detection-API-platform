import io

import pytest

from moderation_api.db.models import ImageMatch, RequestRecord, ReviewItem

PIL = pytest.importorskip("PIL.Image")
from PIL import ImageDraw  # noqa: E402


@pytest.fixture
def settings(settings):
    settings.image_detector = "stub"
    settings.review_sample_rate = 1.0  # every request reaches the review queue
    return settings


def _img(text="words", size=(400, 300), fmt="PNG", **kw) -> bytes:
    im = PIL.new("RGB", (400, 300), "navy")
    d = ImageDraw.Draw(im)
    for i in range(0, 400, 40):
        d.ellipse([i, (i * 7) % 200, i + 60, (i * 7) % 200 + 70], fill=(i % 255, 120, 60))
    d.text((20, 260), text, fill="white")
    buf = io.BytesIO()
    im.resize(size).save(buf, format=fmt, **kw)
    return buf.getvalue()


def _post(client, auth, data, **fields):
    r = client.post(
        "/v1/moderate/image", files={"image": ("m", data, "image/png")}, data=fields, headers=auth
    )
    assert r.status_code == 200, r.text
    return r.json()


def _review(client, db, headers, rid, action="overturn", label="hate"):
    item = db.query(ReviewItem).filter_by(request_id=rid).one()
    r = client.post(
        f"/v1/review/{item.id}/decision", json={"action": action, "label": label}, headers=headers
    )
    assert r.status_code == 200, r.text
    return item.id


def test_same_file_reuses_the_reviewed_decision_without_the_model(
    client, auth, db, app, console_headers, monkeypatch
):
    first = _post(client, auth, _img())
    assert first["decision"]["label"] == "neutral"
    _review(client, db, console_headers(), first["request_id"])

    def boom(*a, **k):
        raise AssertionError("the model must not run")

    monkeypatch.setattr(app.state.registry.get("image"), "predict", boom)
    again = _post(client, auth, _img())
    assert again["model_version"] == "image-match-v1"
    d = again["decision"]
    assert (d["label"], d["recommended_action"], d["needs_review"]) == ("hate", "remove", False)
    assert d["rules_applied"] == ["known_image"]
    assert again["explanation"]["method"] == "known_image"
    # A decided image does not go back to the reviewers.
    assert db.query(ReviewItem).filter_by(request_id=again["request_id"]).count() == 0


def test_same_file_reviewed_as_harmless_is_not_flagged_again(client, auth, db, console_headers):
    data = _img() + b"stubhate"  # trailing bytes: the stub calls it hate
    first = _post(client, auth, data)
    assert first["decision"]["label"] == "hate"
    _review(client, db, console_headers(), first["request_id"], label="neutral")
    assert _post(client, auth, data)["decision"]["recommended_action"] == "allow"


def test_a_lookalike_of_a_harmful_image_goes_to_a_person(client, auth, db, console_headers):
    first = _post(client, auth, _img())
    _review(client, db, console_headers(), first["request_id"])
    copy = _post(client, auth, _img(size=(240, 180), fmt="JPEG", quality=70))
    assert copy["model_version"] == "image-stub-0.0.1"  # the model still ran
    d = copy["decision"]
    assert (d["label"], d["recommended_action"], d["needs_review"]) == ("neutral", "escalate", True)
    assert d["rules_applied"] == ["similar_image"]


def test_a_lookalike_of_a_harmless_image_changes_nothing(client, auth, db, console_headers):
    first = _post(client, auth, _img())
    _review(client, db, console_headers(), first["request_id"], label="neutral")
    copy = _post(client, auth, _img(size=(240, 180), fmt="JPEG", quality=70))
    assert copy["decision"]["rules_applied"] == []


def test_a_caption_changes_the_meaning_so_it_is_neither_stored_nor_matched(
    client, auth, db, console_headers
):
    with_caption = _post(client, auth, _img(), caption="look")
    _review(client, db, console_headers(), with_caption["request_id"])
    assert db.query(ImageMatch).count() == 0
    plain = _post(client, auth, _img())
    _review(client, db, console_headers(), plain["request_id"])
    assert _post(client, auth, _img(), caption="look")["decision"]["rules_applied"] == []


def test_skip_stores_nothing_and_a_disagreeing_second_reviewer_removes_the_match(
    client, auth, db, console_headers, monkeypatch
):
    import moderation_api.services.review as review

    monkeypatch.setattr(review, "selected_for_second_review", lambda _id: True)
    a = _post(client, auth, _img("a"))
    _review(client, db, console_headers(), a["request_id"], action="skip", label=None)
    assert db.query(ImageMatch).count() == 0
    b = _post(client, auth, _img("b"))
    _review(client, db, console_headers(), b["request_id"])
    assert db.query(ImageMatch).count() == 1
    _review(client, db, console_headers("u_second"), b["request_id"], label="neutral")
    db.expire_all()
    assert db.query(ImageMatch).count() == 0


def test_deleting_the_request_deletes_its_match(client, auth, db, console_headers):
    first = _post(client, auth, _img())
    _review(client, db, console_headers(), first["request_id"])
    assert client.delete(f"/v1/requests/{first['request_id']}", headers=auth).status_code == 204
    db.expire_all()
    assert db.query(ImageMatch).count() == 0
    assert db.get(RequestRecord, first["request_id"]).image_phash is None


def test_fingerprint_survives_bad_input():
    from moderation_api.services.image_match import distance, fingerprint

    assert fingerprint(b"\x89PNG\r\n\x1a\nnot really") is None
    assert distance(fingerprint(_img()), fingerprint(_img())) == 0
    assert len(fingerprint(_img())) == 64
