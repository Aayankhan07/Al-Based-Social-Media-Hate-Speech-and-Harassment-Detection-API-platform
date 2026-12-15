import base64
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from moderation_api.detector_server import create_detector_app
from moderation_api.detectors.base import DetectorInput
from moderation_api.detectors.http import HttpDetector
from moderation_api.detectors.image_stub import StubImageDetector
from moderation_api.detectors.image_utils import InvalidImage
from moderation_api.detectors.registry import DetectorRegistry, DetectorUnavailable
from moderation_api.settings import Settings
from tests.conftest import TEST_DB

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@pytest.fixture
def remote():
    s = Settings(
        _env_file=None,
        env="test",
        text_detector="stub",
        image_detector="stub",
        detector_shared_token="tok",
        database_url=TEST_DB,
    )
    return TestClient(create_detector_app(s))


def _patch_client(monkeypatch, client):
    monkeypatch.setattr("moderation_api.detectors.http._make_client", lambda url, t: client)


def _detector(monkeypatch, client, token="tok", **kw):
    _patch_client(monkeypatch, client)
    d = HttpDetector("image", "http://image-detector:8001", timeout_s=5, token=token, **kw)
    d.load()
    return d


def _down_client():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    return httpx.Client(
        base_url="http://image-detector:8001", transport=httpx.MockTransport(refuse)
    )


def test_predict_and_explain_through_http(monkeypatch, remote):
    d = _detector(monkeypatch, remote)
    assert d.version == "image-stub-0.0.1" and d.health()
    inp = DetectorInput(image=PNG, caption="you stubhate")
    out = d.predict(inp)
    assert out.label == "hate" and out.model_version == "image-stub-0.0.1"
    assert d.explain(inp, out).method == "stub"


def test_wrong_token_is_unavailable(monkeypatch, remote):
    d = _detector(monkeypatch, remote, token="nope")
    with pytest.raises(DetectorUnavailable, match="401"):
        d.predict(DetectorInput(image=PNG))


def test_remote_415_becomes_invalid_image(monkeypatch, remote):
    def bad(inp):
        raise InvalidImage("not an image")

    remote.app.state.registry.get("image").predict = bad
    with pytest.raises(InvalidImage):
        _detector(monkeypatch, remote).predict(DetectorInput(image=b"x"))


def test_remote_down_does_not_block_start(monkeypatch):
    d = _detector(monkeypatch, _down_client())
    assert not d.health() and d.version == ""
    with pytest.raises(DetectorUnavailable, match="unreachable"):
        d.predict(DetectorInput(image=PNG))


def test_health_is_cached(monkeypatch, remote):
    t = [0.0]
    d = _detector(monkeypatch, remote, clock=lambda: t[0])
    calls = []
    real_get = remote.get
    monkeypatch.setattr(remote, "get", lambda *a, **k: calls.append(1) or real_get(*a, **k))
    d.health()
    d.health()
    assert calls == []
    t[0] = 11.0
    d.health()
    assert calls == [1]


def test_registry_builds_http_detector_when_url_set(monkeypatch, settings):
    _patch_client(monkeypatch, _down_client())
    settings.image_detector = "clip"  # ignored: the URL wins
    settings.image_detector_url = "http://image-detector:8001"
    r = DetectorRegistry(settings)
    r.load_all()
    assert isinstance(r.get("image"), HttpDetector)
    assert r.health()["image"] == "error"


class TestApiThroughRemoteImageDetector:
    @pytest.fixture
    def settings(self, settings, monkeypatch, remote):
        _patch_client(monkeypatch, remote)
        settings.image_detector_url = "http://image-detector:8001"
        settings.detector_shared_token = "tok"
        return settings

    def _post(self, client, auth, caption="you stubhate"):
        body = {"image_base64": base64.b64encode(PNG).decode(), "caption": caption}
        return client.post("/v1/moderate/image", json=body, headers=auth)

    def test_moderate_image_via_http(self, client, auth):
        r = self._post(client, auth)
        assert r.status_code == 200, r.text
        assert r.json()["model_version"] == "image-stub-0.0.1"
        assert r.json()["decision"]["label"] == "hate"
        assert client.get("/health").json()["detectors"]["image"] == "ok"

    def test_remote_down_is_503(self, client, auth, app):
        app.state.registry.get("image")._client = _down_client()
        r = self._post(client, auth)
        assert r.status_code == 503 and r.json()["type"].endswith("/detector_unavailable")


def _fixed_client(status, content=b"", headers=None):
    def handler(request):
        return httpx.Response(status, content=content, headers=headers or {})

    return httpx.Client(
        base_url="http://image-detector:8001", transport=httpx.MockTransport(handler)
    )


@pytest.mark.parametrize("body", [b"<html>Space is sleeping</html>", b"[1]", b'{"label": 3}'])
def test_200_with_garbage_is_unavailable_not_500(monkeypatch, body):
    d = _detector(monkeypatch, _fixed_client(200, body))
    assert not d.health()
    with pytest.raises(DetectorUnavailable):
        d.predict(DetectorInput(image=PNG))
    out = StubImageDetector().predict(DetectorInput(image=PNG, caption="x"))
    with pytest.raises(DetectorUnavailable):
        d.explain(DetectorInput(image=PNG), out)


def test_problem_details_do_not_leak_url_or_token(monkeypatch):
    d = _detector(monkeypatch, _down_client(), token="s3cret")
    with pytest.raises(DetectorUnavailable) as e:
        d.predict(DetectorInput(image=PNG))
    assert "image-detector" not in str(e.value) and "s3cret" not in str(e.value)
    d2 = _detector(monkeypatch, _fixed_client(500), token="s3cret")
    with pytest.raises(DetectorUnavailable) as e2:
        d2.predict(DetectorInput(image=PNG))
    assert "image-detector" not in str(e2.value) and "s3cret" not in str(e2.value)


def test_down_remote_costs_one_check_per_ttl_under_concurrency(monkeypatch):
    t = [0.0]
    calls = []
    gate = threading.Event()

    def handler(request):
        calls.append(1)
        gate.wait(2)
        raise httpx.ConnectError("refused", request=request)

    client = httpx.Client(
        base_url="http://image-detector:8001", transport=httpx.MockTransport(handler)
    )
    gate.set()
    d = _detector(monkeypatch, client, clock=lambda: t[0])
    assert calls == [1]
    gate.clear()
    t[0] = 11.0
    results = []
    threads = [threading.Thread(target=lambda: results.append(d.health())) for _ in range(8)]
    for th in threads:
        th.start()
    time.sleep(0.3)
    gate.set()
    for th in threads:
        th.join()
    assert calls == [1, 1]  # one extra check, not eight
    assert results == [False] * 8


def test_concurrent_predicts_share_one_detector(monkeypatch, remote):
    d = _detector(monkeypatch, remote)
    errors = []

    def work():
        try:
            assert d.predict(DetectorInput(image=PNG, caption="you stubhate")).label == "hate"
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []


def _scripted_client(predict=None, explain=None, health=None):
    """MockTransport remote: each argument is a dict (200 body) or an Exception to raise."""

    def handler(request):
        script = {"/health": health, "/v1/predict": predict, "/v1/explain": explain}[
            request.url.path
        ]
        if isinstance(script, Exception):
            raise script
        return httpx.Response(200, json=script)

    return httpx.Client(
        base_url="http://image-detector:8001", transport=httpx.MockTransport(handler)
    )


_OK_HEALTH = {"status": "ok", "detector": "image", "version": "image-x", "device": "cpu"}


def _output(**over):
    body = {
        "label": "hate",
        "scores": {"hate": 0.9, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1},
        "explanation": {"method": "pending"},
        "model_version": "image-x",
    }
    body.update(over)
    return body


_BAD_OUTPUTS = {
    "missing_label": _output(scores={"hate": 0.9, "neutral": 0.1}),
    "bad_sum": _output(scores={"hate": 0.5, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1}),
    "not_argmax": _output(label="neutral"),
    "empty_version": _output(model_version=""),
}


@pytest.mark.parametrize("case", list(_BAD_OUTPUTS))
def test_semantically_invalid_output_is_unavailable(monkeypatch, case):
    d = _detector(monkeypatch, _scripted_client(health=_OK_HEALTH, predict=_BAD_OUTPUTS[case]))
    with pytest.raises(DetectorUnavailable, match="invalid answer"):
        d.predict(DetectorInput(image=PNG))
    assert d.version == "image-x"  # an empty remote version never overwrites the known one


def test_probe_crash_does_not_wedge_health(monkeypatch):
    t = [0.0]
    d = _detector(monkeypatch, _scripted_client(health=_OK_HEALTH), clock=lambda: t[0])
    assert d.health()

    def boom(*a, **k):
        raise RuntimeError("client closed")

    real_get = d._client.get
    d._client.get = boom
    t[0] = 11.0
    assert d.health() is False
    d._client.get = real_get
    t[0] = 22.0
    assert d.health() is True


class TestApiWithScriptedRemote:
    @pytest.fixture
    def settings(self, settings):
        settings.image_detector_url = "http://image-detector:8001"
        return settings

    def _post(self, client, auth):
        body = {"image_base64": base64.b64encode(PNG).decode(), "caption": "x"}
        return client.post("/v1/moderate/image", json=body, headers=auth)

    @pytest.mark.parametrize("case", list(_BAD_OUTPUTS))
    def test_invalid_remote_output_is_503(self, client, auth, app, case):
        app.state.registry.get("image")._client = _scripted_client(predict=_BAD_OUTPUTS[case])
        r = self._post(client, auth)
        assert r.status_code == 503 and r.json()["type"].endswith("/detector_unavailable")

    def test_read_timeout_is_503(self, client, auth, app):
        timeout = httpx.ReadTimeout("slow")
        app.state.registry.get("image")._client = _scripted_client(predict=timeout)
        r = self._post(client, auth)
        assert r.status_code == 503 and r.json()["type"].endswith("/detector_unavailable")
        assert "image-detector" not in r.text

    def test_deferred_explanation_with_remote_down_keeps_the_request(self, client, auth, app, db):
        from moderation_api.db.models import RequestRecord

        app.state.registry.get("image")._client = _scripted_client(
            predict=_output(), explain=httpx.ConnectError("refused")
        )
        r = self._post(client, auth)
        assert r.status_code == 200 and r.json()["explanation"]["method"] == "pending"
        db.expire_all()
        row = db.get(RequestRecord, r.json()["request_id"])
        assert row is not None and row.explanation["method"] == "failed"
