import io
import json

import pytest
from fastapi.testclient import TestClient

from moderation_api.logs import configure_logging


@pytest.fixture
def logbuf(app):
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)
    yield buf
    configure_logging("INFO")


def _lines(buf):
    return [json.loads(x) for x in buf.getvalue().splitlines() if x.strip()]


def _requests(buf):
    return [x for x in _lines(buf) if x.get("event") == "request"]


def test_one_json_line_per_moderation_request(client, auth, logbuf):
    r = client.post("/v1/moderate/text", json={"text": "secret words stubhate"}, headers=auth)
    (line,) = _requests(logbuf)
    assert line["request_id"] == r.headers["X-Request-Id"]
    assert line["method"] == "POST" and line["path"] == "/v1/moderate/text"
    assert line["status"] == 200 and isinstance(line["latency_ms"], int)
    assert line["key_prefix"] == auth["Authorization"].removeprefix("Bearer ")[:11]
    assert line["endpoint"] == "text" and line["label"] == "hate"
    assert line["level"] == "info"
    assert "secret words" not in logbuf.getvalue()


def test_cached_key_second_request_still_logs_prefix(client, auth, logbuf):
    prefix = auth["Authorization"].removeprefix("Bearer ")[:11]
    for _ in range(2):
        client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth)
    first, second = _requests(logbuf)
    assert first["key_prefix"] == prefix and second["key_prefix"] == prefix


def test_query_string_not_logged(client, auth, logbuf):
    client.get("/v1/usage?secretparam=topsecret", headers=auth)
    (line,) = _requests(logbuf)
    assert line["path"] == "/v1/usage"
    assert "topsecret" not in logbuf.getvalue()


def test_unauthorised_request_logged_without_key(client, logbuf):
    client.post("/v1/moderate/text", json={"text": "x"})
    (line,) = _requests(logbuf)
    assert line["status"] == 401 and "key_prefix" not in line


def test_health_and_metrics_not_logged(client, logbuf):
    client.get("/health")
    client.get("/metrics")
    assert _requests(logbuf) == []


def test_unhandled_exception_logged_as_500_with_request_id(app, logbuf):
    @app.get("/boom")
    def boom():
        raise RuntimeError("kaboom secret")

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/boom")
    assert r.status_code == 500
    (line,) = _requests(logbuf)
    assert line["status"] == 500 and line["path"] == "/boom"
    assert line["request_id"] and line["request_id"].startswith("req_")
    assert "kaboom" not in logbuf.getvalue()
