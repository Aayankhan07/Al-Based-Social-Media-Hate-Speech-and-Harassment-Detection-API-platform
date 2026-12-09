import jwt
import pytest
from sqlalchemy import event


@pytest.fixture
def key_lookups(app):
    # Counts SELECTs against api_keys, i.e. database round trips spent on auth.
    seen = []

    def on_exec(conn, cursor, statement, params, context, executemany):
        if statement.lstrip().upper().startswith("SELECT") and "FROM api_keys" in statement:
            seen.append(statement)

    event.listen(app.state.engine, "before_cursor_execute", on_exec)
    yield seen
    event.remove(app.state.engine, "before_cursor_execute", on_exec)


def _moderate(client, auth):
    return client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth)


def test_repeat_requests_reuse_the_key_lookup(client, auth, key_lookups):
    assert _moderate(client, auth).status_code == 200
    assert _moderate(client, auth).status_code == 200
    assert _moderate(client, auth).status_code == 200
    assert len(key_lookups) == 1


def test_wrong_secret_with_cached_prefix_still_rejected(client, auth, api_key):
    assert _moderate(client, auth).status_code == 200
    forged = api_key[:-1] + ("A" if api_key[-1] != "A" else "B")
    r = _moderate(client, {"Authorization": f"Bearer {forged}"})
    assert r.status_code == 401


def test_revoke_takes_effect_immediately(client, auth, settings, db):
    from moderation_api.db.models import User

    db.merge(User(id="u_test", email="t@example.com"))
    db.commit()
    assert _moderate(client, auth).status_code == 200  # key now cached
    settings.supabase_jwt_secret = "test-secret"
    tok = jwt.encode({"sub": "u_test", "aud": "authenticated"}, "test-secret", algorithm="HS256")
    r = client.delete("/v1/keys/key_test", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 204
    r = _moderate(client, auth)
    assert r.status_code == 401
    assert r.json()["type"].endswith("key_revoked")


def test_cache_can_be_disabled(app, client, auth, key_lookups):
    app.state.settings.api_key_cache_seconds = 0
    _moderate(client, auth)
    _moderate(client, auth)
    assert len(key_lookups) == 2
