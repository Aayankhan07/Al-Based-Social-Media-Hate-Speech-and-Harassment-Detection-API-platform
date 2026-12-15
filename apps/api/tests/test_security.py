"""Security regression tests; names carry the OWASP API Security Top 10 (2023) item."""

import io
import logging
import re

import jwt
import structlog

from moderation_api.auth import generate_key
from moderation_api.db.models import ApiKey
from moderation_api.logs import configure_logging


def _second_key(db) -> dict:
    key, prefix, h = generate_key("test")
    db.add(
        ApiKey(
            id="key_other",
            user_id="u_test",
            name="other",
            environment="test",
            prefix=prefix,
            key_hash=h,
        )
    )
    db.commit()
    return {"Authorization": f"Bearer {key}"}


def _jwt(settings, sub="u_jwt") -> dict:
    settings.supabase_jwt_secret = "test-secret"
    tok = jwt.encode(
        {"sub": sub, "email": f"{sub}@example.com", "aud": "authenticated"},
        "test-secret",
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {tok}"}


def test_api1_feedback_on_another_keys_request_is_404(client, auth, db):
    rid = client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth).json()[
        "request_id"
    ]
    other = _second_key(db)
    r = client.post(
        "/v1/feedback", json={"request_id": rid, "correct_label": "hate"}, headers=other
    )
    assert r.status_code == 404
    # Control: the owning key can reach the same request, so the 404 is about ownership.
    own = client.post(
        "/v1/feedback", json={"request_id": rid, "correct_label": "hate"}, headers=auth
    )
    assert own.status_code == 202


def test_api2_right_prefix_wrong_secret_is_401_even_when_cached(client, auth, api_key):
    assert client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth).status_code == 200
    forged = api_key[:-1] + ("A" if api_key[-1] != "A" else "B")
    assert forged != api_key and forged[:11] == api_key[:11]
    r = client.post(
        "/v1/moderate/text", json={"text": "hi"}, headers={"Authorization": f"Bearer {forged}"}
    )
    assert r.status_code == 401


def test_api2_console_jwt_is_not_an_api_key(client, settings):
    r = client.post("/v1/moderate/text", json={"text": "hi"}, headers=_jwt(settings))
    assert r.status_code == 401


def test_api2_unsigned_jwt_is_rejected(client, settings):
    settings.supabase_jwt_secret = "test-secret"
    tok = jwt.encode({"sub": "u_jwt", "aud": "authenticated"}, "", algorithm="none")
    assert client.get("/v1/keys", headers={"Authorization": f"Bearer {tok}"}).status_code == 401


def test_api3_key_responses_never_carry_hashes(client, settings):
    h = _jwt(settings)
    created = client.post("/v1/keys", json={"name": "k"}, headers=h)
    assert created.status_code in (200, 201)
    listed = client.get("/v1/keys", headers=h).json()
    assert listed
    for body in (created.json(), *listed):
        assert "key_hash" not in body and "user_id" not in body
    assert all("key" not in k for k in listed)


def test_api8_cors_refuses_other_origins(client):
    r = client.options(
        "/v1/moderate/text",
        headers={
            "Origin": "https://not-the-console.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in r.headers


def test_api8_raw_text_is_not_logged_at_info(client, auth, caplog):
    # Phase 6 logs through structlog's PrintLogger (not stdlib logging), so caplog alone proves
    # nothing: capture the structlog stream too.
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)
    try:
        caplog.set_level(logging.INFO)
        client.post("/v1/moderate/text", json={"text": "unique marker zq81x"}, headers=auth)
        # Control: the capture is live (an access line was written) and would show the marker.
        assert '"event": "request"' in buf.getvalue()
        structlog.get_logger("control").info("probe", text="unique marker zq81x")
        assert "zq81x" in buf.getvalue()
        buf.seek(0)
        buf.truncate()
        client.post("/v1/moderate/text", json={"text": "other marker zq82x"}, headers=auth)
        assert '"event": "request"' in buf.getvalue()
        assert "zq82x" not in buf.getvalue()
        assert "zq81x" not in caplog.text and "zq82x" not in caplog.text
    finally:
        configure_logging("INFO")


def test_api8_openapi_contains_no_real_keys(client):
    body = client.get("/openapi.json").text
    assert '"paths"' in body
    assert not re.search(r"mk_(live|test)_[A-Za-z0-9]{32}", body)
