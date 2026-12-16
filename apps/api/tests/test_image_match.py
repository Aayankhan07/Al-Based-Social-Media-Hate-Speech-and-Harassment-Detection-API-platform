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


@pytest.fixture(autouse=True)
def words(app):
    """What the image detector "reads" in the picture: decisions are reused only with text."""
    det = app.state.registry.get("image")
    real = det.predict
    state = {"ocr": "some words"}

    def predict(inp):
        out = real(inp)
        out.extra["ocr_text"] = state["ocr"]
        return out

    det.predict = predict
    return state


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


def test_a_harmless_decision_is_not_reused(client, auth, db, console_headers):
    # Reviewers see the words, not the picture, so they cannot clear a picture for everyone.
    data = _img() + b"stubhate"  # trailing bytes: the stub calls it hate
    first = _post(client, auth, data)
    _review(client, db, console_headers(), first["request_id"], label="neutral")
    assert db.query(ImageMatch).count() == 0
    assert _post(client, auth, data)["decision"]["label"] == "hate"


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


@pytest.mark.parametrize("action", ["agree", "overturn"])
def test_a_threat_is_never_reused_so_it_is_escalated_every_time(
    client, auth, db, console_headers, words, action
):
    words["ocr"] = "i know where you live"
    first = _post(client, auth, _img())
    assert first["decision"]["policy_category"] == "threat"
    _review(client, db, console_headers(), first["request_id"], action=action, label="harassment")
    again = _post(client, auth, _img())["decision"]
    assert (again["policy_category"], again["recommended_action"]) == ("threat", "escalate")


def test_nothing_is_reused_when_the_reviewer_saw_no_text(
    client, auth, db, api_key, console_headers, words
):
    from moderation_api.db.models import ApiKey

    words["ocr"] = ""
    a = _post(client, auth, _img("a"))
    _review(client, db, console_headers(), a["request_id"])
    words["ocr"] = "some words"
    db.get(ApiKey, "key_test").store_inputs = False
    db.commit()
    client.app.state.key_cache.drop(api_key[:11])
    b = _post(client, auth, _img("b"))
    _review(client, db, console_headers(), b["request_id"])
    assert db.query(ImageMatch).count() == 0


def test_conflicting_decisions_on_the_same_file_cancel_each_other(
    client, auth, db, console_headers
):
    a, b, c = (_post(client, auth, _img())["request_id"] for _ in range(3))
    _review(client, db, console_headers(), a, label="hate")
    _review(client, db, console_headers(), b, label="hate")
    assert db.query(ImageMatch).count() == 1
    _review(client, db, console_headers(), c, label="neutral")
    db.expire_all()
    assert db.query(ImageMatch).count() == 0


def test_the_database_connection_is_released_before_the_model_runs(client, auth, app, monkeypatch):
    det = app.state.registry.get("image")
    real, seen = det.predict, []

    from sqlalchemy import event

    open_tx = {"n": 0}
    event.listen(app.state.engine, "begin", lambda c: open_tx.__setitem__("n", open_tx["n"] + 1))
    for name in ("commit", "rollback"):
        event.listen(app.state.engine, name, lambda c: open_tx.__setitem__("n", open_tx["n"] - 1))

    def predict(inp):
        seen.append(open_tx["n"])
        return real(inp)

    monkeypatch.setattr(det, "predict", predict)
    _post(client, auth, _img())
    assert seen == [0]


def test_plain_pictures_have_no_lookalike_hash():
    from moderation_api.services.image_match import fingerprint

    def png(im):
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue()

    assert fingerprint(png(PIL.new("RGB", (300, 300), "red"))) is None
    note = PIL.new("RGB", (800, 600), "white")
    ImageDraw.Draw(note).text((20, 20), "kill all of them now", fill="black")
    assert fingerprint(png(note)) is None


def test_very_large_pictures_are_not_hashed():
    from moderation_api.services.image_match import MAX_PIXELS, fingerprint

    buf = io.BytesIO()
    PIL.new("1", (MAX_PIXELS // 1000 + 1, 1000)).save(buf, "PNG")
    assert fingerprint(buf.getvalue()) is None
