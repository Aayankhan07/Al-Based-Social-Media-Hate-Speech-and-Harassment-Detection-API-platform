import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from moderation_api.auth_console import require_role
from moderation_api.db.models import AuditLog, User
from moderation_api.errors import ApiError, register_error_handlers


def test_me_returns_role(client, console_headers):
    r = client.get("/v1/me", headers=console_headers("u_admin", "admin"))
    assert r.status_code == 200
    assert r.json() == {"id": "u_admin", "email": "u_admin@example.com", "role": "admin"}


def test_me_needs_console_session(client, auth):
    assert client.get("/v1/me", headers=auth).status_code == 401


def test_require_role_ranks_admin_above_reviewer():
    dep = require_role("reviewer")
    assert dep(user=User(id="a", email="a", role="admin")).id == "a"
    assert dep(user=User(id="r", email="r", role="reviewer")).id == "r"
    with pytest.raises(ApiError) as e:
        dep(user=User(id="d", email="d", role="developer"))
    assert e.value.status == 403 and e.value.type == "forbidden"


def test_key_revocation_is_audited(client, console_headers, db):
    h = console_headers("u_dev", "developer")
    kid = client.post("/v1/keys", json={"name": "k"}, headers=h).json()["id"]
    assert client.delete(f"/v1/keys/{kid}", headers=h).status_code == 204
    row = db.query(AuditLog).filter_by(action="key.revoked").one()
    assert row.subject == kid and row.actor_id == "u_dev"


def test_api_error_extra_fields_reach_problem_body():
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/x")
    def x():
        raise ApiError(409, "promotion_blocked", "blocked", extra={"reasons": ["a", "b"]})

    body = TestClient(app).get("/x").json()
    assert body["status"] == 409 and body["title"] == "Promotion blocked"
    assert body["reasons"] == ["a", "b"]
