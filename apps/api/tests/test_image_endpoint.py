import base64
import hashlib

import pytest

from moderation_api.db.models import RequestRecord

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@pytest.fixture
def settings(settings):
    settings.image_detector = "stub"
    return settings


def _post(client, auth, data=PNG, **fields):
    files = {"image": ("m.png", data, "image/png")}
    return client.post("/v1/moderate/image", files=files, data=fields, headers=auth)


def test_multipart_ok_and_logged(client, auth, db):
    r = _post(client, auth, caption="you stubhate", language="auto")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_version"] == "image-stub-0.0.1"
    assert body["decision"]["label"] == "hate"
    assert body["ocr_text"] == ""
    assert body["explanation"]["regions"][0]["w"] == 0.5
    assert body["language_detected"] == "en"
    row = db.get(RequestRecord, body["request_id"])
    assert row.endpoint == "image"
    assert row.input_hash == hashlib.sha256(PNG).hexdigest()


def test_json_base64_ok(client, auth):
    r = client.post(
        "/v1/moderate/image",
        json={"image_base64": base64.b64encode(PNG).decode(), "caption": "nice"},
        headers=auth,
    )
    assert r.status_code == 200
    assert r.json()["decision"]["label"] == "neutral"


def test_no_text_language_is_und(client, auth):
    assert _post(client, auth).json()["language_detected"] == "und"


def test_errors(client, auth, settings):
    assert _post(client, auth, data=b"GIF89a" + b"0" * 20).status_code == 415
    r = client.post("/v1/moderate/image", json={"image_base64": "%%%"}, headers=auth)
    assert r.status_code == 400
    assert _post(client, auth, caption="x" * 2001).status_code == 400
    assert _post(client, auth, language="fr").status_code == 422
    settings.max_image_bytes = 10
    assert _post(client, auth).status_code == 413
    assert client.post("/v1/moderate/image", files={"image": ("m.png", PNG)}).status_code == 401


def test_detector_missing_is_503(client, auth, app):
    app.state.registry._detectors.pop("image")
    r = _post(client, auth)
    assert r.status_code == 503
    assert r.json()["type"].endswith("detector_unavailable")
