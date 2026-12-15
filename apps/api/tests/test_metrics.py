from moderation_api.main import create_app


def _types(body: str) -> dict[str, str]:
    out = {}
    for line in body.splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split(" ", 3)
            out[name] = kind
    return out


def test_metrics_endpoint_exposes_http_and_custom_metrics(client, auth):
    client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth)
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    types = _types(r.text)
    assert types["http_requests_total"] == "counter"
    assert types["http_request_duration_seconds"] == "histogram"
    assert types["http_requests_inprogress"] == "gauge"
    assert types["moderation_label_total"] == "counter"
    assert types["detector_latency_seconds"] == "histogram"
    assert types["detector_errors_total"] == "counter"
    assert types["rate_limited_total"] == "counter"
    assert types["review_items_created_total"] == "counter"
    assert 'handler="/v1/moderate/text"' in r.text


def test_metrics_needs_no_auth_and_skips_itself(client):
    client.get("/metrics")
    body = client.get("/metrics").text
    assert 'handler="/metrics"' not in body
    assert 'handler="/health"' not in body


def test_two_apps_in_one_process(settings):
    # Tests and uvicorn reloads build several apps; metric registration must not collide.
    create_app(settings)
    create_app(settings)


def test_metrics_use_route_templates_and_leak_no_ids_or_unknown_paths(client, auth):
    rid = "req_01HZZZZZZZZZZZZZZZZZZZZZZZ"
    r = client.get(f"/v1/requests/{rid}/explanation", headers=auth)
    assert r.status_code == 404
    client.delete(f"/v1/requests/{rid}", headers=auth)
    client.get("/no/such/path/secret-token-123")
    body = client.get("/metrics").text
    assert 'handler="/v1/requests/{request_id}/explanation"' in body
    assert 'handler="/v1/requests/{request_id}"' in body
    assert rid not in body
    assert "secret-token-123" not in body
    assert "/no/such/path" not in body
    assert auth["Authorization"].split(" ", 1)[1] not in body


def test_inprogress_gauge_is_1_during_request_and_0_after():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from moderation_api.observability import setup_metrics

    bare = FastAPI()
    registry = setup_metrics(bare)
    labels = {"method": "GET", "handler": "/probe"}
    seen = []

    @bare.get("/probe")
    def probe():
        seen.append(registry.get_sample_value("http_requests_inprogress", labels))
        return {}

    TestClient(bare).get("/probe")
    assert seen == [1.0]
    assert registry.get_sample_value("http_requests_inprogress", labels) == 0.0
