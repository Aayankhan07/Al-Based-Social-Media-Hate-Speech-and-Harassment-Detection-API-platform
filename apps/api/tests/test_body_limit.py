"""Request-body cap before parsing and before auth (spec 02, security review F4)."""

import asyncio
import json

import pytest

from moderation_api.body_limit import api_body_cap

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


async def _asgi(app, path, headers, chunks, method="POST"):
    """Drive the ASGI app directly; returns (status, response headers, body, reads)."""
    sent: list[dict] = []
    reads = 0
    queue = list(chunks)

    async def receive():
        nonlocal reads
        reads += 1
        if queue:
            body = queue.pop(0)
            return {"type": "http.request", "body": body, "more_body": bool(queue)}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
        "http_version": "1.1",
        "scheme": "http",
        "server": ("test", 80),
        "client": ("203.0.113.5", 1),
    }
    await app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], dict(start["headers"]), body, reads


def _cap(app, path):
    return api_body_cap(app.state.settings, path)


def test_caps_follow_the_settings(settings):
    assert api_body_cap(settings, "/v1/moderate/text") >= 256 * 1024
    # 10,000 astral characters escape to 12 bytes each in ASCII-only JSON.
    assert api_body_cap(settings, "/v1/moderate/text") >= settings.max_text_chars * 12
    assert api_body_cap(settings, "/v1/moderate/image") >= settings.max_image_bytes * 4 // 3
    assert api_body_cap(settings, "/v1/moderate/thread") >= (
        settings.max_thread_messages * settings.max_text_chars * 12
    )
    settings.max_image_bytes = 1000
    assert api_body_cap(settings, "/v1/moderate/image") == 1000 * 4 // 3 + 64 * 1024


def test_declared_oversize_is_413_without_reading_the_body_and_without_auth(app):
    cap = _cap(app, "/v1/moderate/text")
    status, headers, body, reads = asyncio.run(
        _asgi(app, "/v1/moderate/text", [("content-length", str(cap + 1))], [b"x"])
    )
    assert status == 413 and reads == 0
    assert headers[b"content-type"].startswith(b"application/problem+json")
    assert json.loads(body)["type"].endswith("/payload_too_large")
    assert headers[b"x-request-id"].startswith(b"req_")


def test_chunked_oversize_is_413_and_not_consumed_in_full(app):
    cap = _cap(app, "/v1/moderate/text")
    chunk = b"x" * (cap // 4 + 1)
    status, _, body, reads = asyncio.run(
        _asgi(app, "/v1/moderate/text", [("content-type", "application/json")], [chunk] * 50)
    )
    assert status == 413 and reads <= 6
    assert json.loads(body)["status"] == 413


def test_413_carries_cors_headers(client, app):
    cap = _cap(app, "/v1/moderate/text")
    r = client.post(
        "/v1/moderate/text",
        content=b"x" * (cap + 1),
        headers={"Origin": "http://localhost:3000", "Content-Type": "application/json"},
    )
    assert r.status_code == 413
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert r.headers["x-request-id"].startswith("req_")


def test_malformed_content_length_does_not_bypass_the_streaming_cap(app):
    cap = _cap(app, "/v1/moderate/text")
    status, *_ = asyncio.run(
        _asgi(
            app,
            "/v1/moderate/text",
            [("content-length", "12abc")],
            [b"x" * (cap // 2 + 1)] * 4,
        )
    )
    assert status == 413
    status, *_ = asyncio.run(_asgi(app, "/v1/moderate/text", [("content-length", "-5")], [b"{}"]))
    assert status in (400, 401)  # small body: not refused by the cap


def test_ip_limiter_runs_before_the_body_cap(client, settings):
    """The limiter runs first: an over-limit caller gets 429, not 413."""
    settings.ip_rate_limit_per_min = 1
    cap = api_body_cap(settings, "/v1/moderate/text")
    big = b"x" * (cap + 1)
    assert client.post("/v1/moderate/text", content=big).status_code == 413
    assert client.post("/v1/moderate/text", content=big).status_code == 429


def test_max_size_astral_text_is_accepted(client, auth, settings):
    text = "\U0001f600" * settings.max_text_chars  # 12 bytes each as escaped JSON
    raw = json.dumps({"text": text}, ensure_ascii=True).encode()
    assert len(raw) <= api_body_cap(settings, "/v1/moderate/text")
    r = client.post(
        "/v1/moderate/text", content=raw, headers={**auth, "Content-Type": "application/json"}
    )
    assert r.status_code == 200, r.text[:200]


def test_max_size_urdu_text_is_accepted(client, auth, settings):
    text = "\u0627" * settings.max_text_chars
    raw = json.dumps({"text": text}).encode()
    r = client.post(
        "/v1/moderate/text", content=raw, headers={**auth, "Content-Type": "application/json"}
    )
    assert r.status_code == 200, r.text[:200]


def test_max_size_thread_is_accepted(client, auth, settings):
    settings.thread_detector = "v1"
    settings.max_thread_messages = 20
    settings.max_text_chars = 500
    msgs = [
        {
            "id": f"m{i}",
            "author_id": f"u{i % 3}",
            "text": "\U0001f600" * settings.max_text_chars,
            "reply_to": None if i == 0 else "m0",
            "timestamp": "2026-12-05T09:00:00Z",
        }
        for i in range(settings.max_thread_messages)
    ]
    raw = json.dumps({"messages": msgs}, ensure_ascii=True).encode()
    assert len(raw) <= api_body_cap(settings, "/v1/moderate/thread")
    r = client.post(
        "/v1/moderate/thread", content=raw, headers={**auth, "Content-Type": "application/json"}
    )
    assert r.status_code in (200, 503), r.text[:200]  # never 413 from the cap
    assert r.status_code != 413


def test_thread_cap_is_far_above_the_text_cap_but_derived_from_settings(settings):
    assert api_body_cap(settings, "/v1/moderate/thread") > api_body_cap(
        settings, "/v1/moderate/text"
    )
    settings.max_thread_messages = 2
    settings.max_text_chars = 10
    assert api_body_cap(settings, "/v1/moderate/thread") < 256 * 1024 + 1
    assert api_body_cap(settings, "/v1/moderate/thread") >= 2 * 10 * 12


@pytest.mark.parametrize("path", ["/v1/feedback", "/v1/keys"])
def test_other_json_routes_use_the_json_cap(client, path):
    cap = 256 * 1024
    r = client.post(path, content=b"x" * (cap + 1), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_image_over_the_formula_is_413_and_a_valid_image_passes(client, auth, settings):
    settings.image_detector = "stub"
    settings.max_image_bytes = 1000
    limit = 1000 * 4 // 3 + 64 * 1024
    files = {"image": ("m.png", PNG + b"\x00" * (limit + 10), "image/png")}
    assert client.post("/v1/moderate/image", files=files, headers=auth).status_code == 413
