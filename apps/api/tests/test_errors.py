def _assert_problem(r, status, type_):
    assert r.status_code == status
    assert r.headers["content-type"].startswith("application/problem+json")
    b = r.json()
    assert b["status"] == status
    assert b["type"].endswith("/" + type_)
    assert b["instance"] == "/v1/moderate/text"
    assert b["request_id"].startswith("req_")
    return b


def test_validation_error(client, auth):
    b = _assert_problem(
        client.post("/v1/moderate/text", json={}, headers=auth), 400, "validation_error"
    )
    assert b["errors"][0]["loc"] == ["body", "text"]


def test_payload_too_large(client, settings, auth):
    big = "a" * (settings.max_text_chars + 1)
    _assert_problem(
        client.post("/v1/moderate/text", json={"text": big}, headers=auth), 413, "payload_too_large"
    )


def test_unsupported_language(client, auth):
    _assert_problem(
        client.post("/v1/moderate/text", json={"text": "hi", "language": "fr"}, headers=auth),
        422,
        "unsupported_language",
    )


def test_detector_timeout_503(app, client, monkeypatch, auth):
    from moderation_api.detectors.registry import DetectorTimeout

    def boom(*a, **k):
        raise DetectorTimeout("slow")

    monkeypatch.setattr(app.state.registry, "run", boom)
    _assert_problem(
        client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth),
        503,
        "detector_unavailable",
    )


def test_unexpected_500(app, monkeypatch, auth):
    from fastapi.testclient import TestClient

    def boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(app.state.registry, "run", boom)
    # DECISION: Starlette 1.x reads raise_server_exceptions only in the constructor.
    client = TestClient(app, raise_server_exceptions=False)
    b = _assert_problem(
        client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth), 500, "internal_error"
    )
    assert "kaboom" not in b["detail"]
