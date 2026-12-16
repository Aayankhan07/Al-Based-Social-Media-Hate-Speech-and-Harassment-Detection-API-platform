import pytest
from fastapi.testclient import TestClient

from checker import create_app

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(stub=True))


def check(client, text=None, image=None):
    data = {} if text is None else {"text": text}
    files = {} if image is None else {"image": ("a.png", image, "image/png")}
    return client.post("/check", data=data, files=files)


def test_safe_text(client):
    body = check(client, "have a nice day").json()
    assert body["verdict"] == "safe"
    assert body["confidence"] == pytest.approx(0.97)
    assert body["language"] == "en"
    assert body["needs_person"] is False
    assert body["words_read"] is None


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        ("you stubhate", "hate"),
        ("you stubharass", "harassment"),
        ("you stuboffend", "offensive"),
    ],
)
def test_harmful_text(client, text, verdict):
    assert check(client, text).json()["verdict"] == verdict


def test_threat_the_model_missed_is_not_safe(client):
    body = check(client, "i know where you live").json()
    assert body["verdict"] == "threat"
    # The model's score belongs to its own label ("neutral"), so it is not shown for a threat.
    assert body["confidence"] is None
    assert body["needs_person"] is True


def test_language_is_detected(client):
    assert check(client, "تم بہت اچھے ہو").json()["language"] == "ur"
    assert check(client, "tum kya kar rahe ho bhai").json()["language"] == "ur-Latn"


def test_image_without_words(client):
    body = check(client, image=PNG).json()
    assert body["verdict"] == "safe"
    assert body["words_read"] == ""
    assert body["language"] is None


def test_image_with_text_uses_both(client):
    assert check(client, "you stubhate", PNG).json()["verdict"] == "hate"


def test_image_model_alone_asks_for_a_person(client):
    body = check(client, image=PNG + b"stubhate").json()
    assert body["verdict"] == "hate"
    assert body["needs_person"] is True


def test_nothing_to_check(client):
    r = check(client, "   ")
    assert r.status_code == 400
    assert "error" in r.json()


def test_too_long_text(client):
    assert check(client, "a" * 10_001).status_code == 413


def test_too_big_image(client):
    assert check(client, image=PNG + b"0" * (5 * 1024 * 1024)).status_code == 413


def test_not_an_image(client):
    assert check(client, image=b"hello").status_code == 415


def test_model_failure_gives_a_plain_message(client, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(client.app.state.registry, "run", broken)
    r = check(client, "hello")
    assert r.status_code == 503
    assert "secret" not in r.text


def test_one_image_at_a_time(client):
    with client.app.state.image_lock:
        r = check(client, image=PNG)
        assert r.status_code == 503
        assert "still being checked" in r.json()["error"]
        assert check(client, "hello").status_code == 200
    assert check(client, image=PNG).status_code == 200


def test_a_failed_image_frees_the_place(client, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(client.app.state.registry, "run", lambda *a, **k: 1 / 0)
        assert check(client, image=PNG).status_code == 503
    assert check(client, image=PNG).status_code == 200
