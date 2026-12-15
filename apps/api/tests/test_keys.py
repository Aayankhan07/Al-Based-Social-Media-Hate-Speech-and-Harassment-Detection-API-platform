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


def _colliding_generator(monkeypatch, module, existing_prefix, collisions):
    """generate_key that returns `existing_prefix` the first `collisions` times, then real keys."""
    from moderation_api.auth import generate_key, hash_key

    calls = {"n": 0}

    def fake(environment):
        calls["n"] += 1
        if calls["n"] <= collisions:
            key = f"{existing_prefix}{'x' * 32}"[: len(existing_prefix) + 32]
            return key, existing_prefix, hash_key(key)
        return generate_key(environment)

    monkeypatch.setattr(module, "generate_key", fake)
    return calls


def test_key_creation_retries_on_a_prefix_collision(client, jwt_auth, api_key, db, monkeypatch):
    from moderation_api import auth
    from moderation_api.db.models import ApiKey

    prefix = db.get(ApiKey, "key_test").prefix
    calls = _colliding_generator(monkeypatch, auth, prefix, collisions=2)
    r = client.post("/v1/keys", json={"name": "again"}, headers=jwt_auth)
    assert r.status_code == 201 and r.json()["prefix"] != prefix
    assert calls["n"] == 3


def test_key_creation_gives_a_problem_when_every_attempt_collides(
    client, jwt_auth, api_key, db, monkeypatch
):
    from moderation_api import auth
    from moderation_api.db.models import ApiKey

    prefix = db.get(ApiKey, "key_test").prefix
    _colliding_generator(monkeypatch, auth, prefix, collisions=99)
    r = client.post("/v1/keys", json={"name": "again"}, headers=jwt_auth)
    assert r.status_code == 503 and r.json()["type"].endswith("/key_creation_failed")


def test_cli_create_key_retries_on_a_prefix_collision(app, db, api_key, monkeypatch, capsys):
    from moderation_api import auth, cli
    from moderation_api.db.models import ApiKey, User

    prefix = db.get(ApiKey, "key_test").prefix
    db.add(User(id="u_cli", email="c@example.com"))
    db.commit()
    monkeypatch.setattr(cli, "_session_factory", lambda: lambda: app.state.session_factory())
    calls = _colliding_generator(monkeypatch, auth, prefix, collisions=1)
    cli.main(["create-key", "--user-id", "u_cli", "--name", "n"])
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert out.startswith("mk_test_") and calls["n"] == 2


def test_token_without_sub_is_401(client, settings):
    settings.supabase_jwt_secret = "test-secret"
    tok = jwt.encode({"aud": "authenticated"}, "test-secret", algorithm="HS256")
    r = client.get("/v1/me", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 401 and r.json()["type"].endswith("/unauthorized")
