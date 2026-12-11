from tests.helpers_governance import add_version


def test_models_need_admin(client, console_headers):
    assert client.get("/v1/models", headers=console_headers()).status_code == 403


def test_list_promote_and_report(client, console_headers, db):
    add_version(db, "t1")
    add_version(db, "i1", detector="image")
    h = console_headers("u_admin", "admin")
    assert [m["version"] for m in client.get("/v1/models?detector=text", headers=h).json()] == [
        "t1"
    ]
    r = client.post("/v1/models/t1/promote", json={"to": "shadow"}, headers=h)
    assert r.status_code == 200 and r.json()["status"] == "shadow"
    rep = client.get("/v1/models/t1/shadow-report", headers=h).json()
    assert rep["n_predictions"] == 0 and rep["agreement"] is None and rep["min_predictions"] == 1000


def test_blocked_promotion_is_409_with_reasons(client, console_headers, db):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow")
    r = client.post(
        "/v1/models/t2/promote", json={"to": "active"}, headers=console_headers("u_admin", "admin")
    )
    assert r.status_code == 409 and r.json()["type"].endswith("/promotion_blocked")
    assert r.json()["reasons"] == [
        "0 shadow predictions; need at least 1000",
        "agreement with active n/a is below 85%; give an override note to proceed",
    ]


def test_unknown_version_and_bad_target(client, console_headers):
    h = console_headers("u_admin", "admin")
    assert (
        client.post("/v1/models/nope/promote", json={"to": "shadow"}, headers=h).status_code == 404
    )
    assert client.get("/v1/models/nope/shadow-report", headers=h).status_code == 404
    assert client.post("/v1/models/x/promote", json={"to": "deleted"}, headers=h).status_code == 400


def test_promotion_conflict_is_409_conflict(client, console_headers, db, monkeypatch):
    from moderation_api.services.governance import PromotionConflict

    add_version(db, "t1", "candidate")

    def racing(*a, **k):
        raise PromotionConflict("another promotion changed this detector; retry")

    monkeypatch.setattr("moderation_api.routers.models.promote", racing)
    r = client.post(
        "/v1/models/t1/promote",
        json={"to": "shadow"},
        headers=console_headers("u_admin", "admin"),
    )
    assert r.status_code == 409 and r.json()["type"].endswith("/conflict")
