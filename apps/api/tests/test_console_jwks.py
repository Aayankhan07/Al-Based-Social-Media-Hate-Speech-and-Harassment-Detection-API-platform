import json

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from moderation_api import auth_console

SUPABASE_URL = "https://proj.supabase.co"


def _jwk(private_key, kid):
    d = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(private_key.public_key()))
    return {**d, "kid": kid, "alg": "ES256", "use": "sig"}


@pytest.fixture
def signing_key(monkeypatch):
    # Supabase projects with asymmetric JWT signing keys publish them as JWKS.
    key = ec.generate_private_key(ec.SECP256R1())
    jwks = {"keys": [_jwk(key, "kid1")]}
    seen = []

    def fake_fetch(self):
        seen.append(self.uri)
        return jwks

    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", fake_fetch)
    auth_console._jwks_client.cache_clear()
    yield key, seen
    auth_console._jwks_client.cache_clear()


def _es256(key, kid="kid1", **claims):
    payload = {"sub": "u_es", "email": "es@example.com", "aud": "authenticated", **claims}
    return jwt.encode(payload, key, algorithm="ES256", headers={"kid": kid})


def test_es256_session_verified_with_project_jwks(client, settings, signing_key):
    key, seen = signing_key
    settings.supabase_url = SUPABASE_URL
    r = client.get("/v1/keys", headers={"Authorization": f"Bearer {_es256(key)}"})
    assert r.status_code == 200
    assert seen == [f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json"]


def test_es256_session_signed_by_other_key_rejected(client, settings, signing_key):
    settings.supabase_url = SUPABASE_URL
    other = ec.generate_private_key(ec.SECP256R1())
    r = client.get("/v1/keys", headers={"Authorization": f"Bearer {_es256(other)}"})
    assert r.status_code == 401


def test_es256_session_without_supabase_url_rejected(client, settings, signing_key):
    key, _ = signing_key
    settings.supabase_url = ""
    r = client.get("/v1/keys", headers={"Authorization": f"Bearer {_es256(key)}"})
    assert r.status_code == 401
