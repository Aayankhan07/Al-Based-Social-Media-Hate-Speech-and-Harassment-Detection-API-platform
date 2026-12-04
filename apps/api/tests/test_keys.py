import jwt
import pytest


@pytest.fixture
def jwt_auth(settings):
    settings.supabase_jwt_secret = "test-secret"
    tok = jwt.encode(
        {"sub": "u_jwt", "email": "j@example.com", "aud": "authenticated"},
        "test-secret",
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {tok}"}


def test_create_list_revoke(client, jwt_auth):
    r = client.post("/v1/keys", json={"name": "prod", "environment": "live"}, headers=jwt_auth)
    assert r.status_code == 201 and r.json()["key"].startswith("mk_live_")
    kid = r.json()["id"]
    lst = client.get("/v1/keys", headers=jwt_auth).json()
    assert lst[0]["id"] == kid and "key" not in lst[0]
    assert client.delete(f"/v1/keys/{kid}", headers=jwt_auth).status_code == 204
    assert client.get("/v1/keys", headers=jwt_auth).json()[0]["revoked_at"]


def test_created_key_authenticates(client, jwt_auth):
    key = client.post("/v1/keys", json={"name": "t"}, headers=jwt_auth).json()["key"]
    r = client.post(
        "/v1/moderate/text", json={"text": "hi"}, headers={"Authorization": f"Bearer {key}"}
    )
    assert r.status_code == 200


def test_cannot_revoke_other_users_key(client, jwt_auth, api_key):
    assert client.delete("/v1/keys/key_test", headers=jwt_auth).status_code == 404


def test_api_key_cannot_manage_keys(client, auth):
    assert client.get("/v1/keys", headers=auth).status_code == 401


def test_bad_jwt(client, settings):
    settings.supabase_jwt_secret = "test-secret"
    assert client.get("/v1/keys", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_jwt_without_secret_configured_rejected(client):
    # server has no SUPABASE_JWT_SECRET; any token must be refused
    tok = jwt.encode({"sub": "u", "aud": "authenticated"}, "x" * 32, algorithm="HS256")
    assert client.get("/v1/keys", headers={"Authorization": f"Bearer {tok}"}).status_code == 401
