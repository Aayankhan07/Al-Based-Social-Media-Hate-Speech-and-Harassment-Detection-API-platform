import hmac

from moderation_api.auth import generate_key, hash_key


def test_generate_key_format():
    key, prefix, h = generate_key("test")
    assert key.startswith("mk_test_") and len(key) == len("mk_test_") + 32
    assert prefix == key[:11]
    assert hmac.compare_digest(h, hash_key(key))
    assert generate_key("test")[0] != key


def test_missing_header_401(client):
    r = client.post("/v1/moderate/text", json={"text": "hi"})
    assert r.status_code == 401 and r.json()["type"].endswith("/unauthorized")


def test_bad_key_401(client):
    r = client.post(
        "/v1/moderate/text",
        json={"text": "hi"},
        headers={"Authorization": "Bearer mk_test_" + "x" * 32},
    )
    assert r.status_code == 401


def test_revoked_key_401(client, db, api_key):
    from datetime import UTC, datetime

    from moderation_api.db.models import ApiKey

    k = db.query(ApiKey).one()
    k.revoked_at = datetime.now(UTC)
    db.commit()
    r = client.post(
        "/v1/moderate/text", json={"text": "hi"}, headers={"Authorization": f"Bearer {api_key}"}
    )
    assert r.status_code == 401 and r.json()["type"].endswith("/key_revoked")


def test_valid_key_200(client, auth):
    assert client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth).status_code == 200
