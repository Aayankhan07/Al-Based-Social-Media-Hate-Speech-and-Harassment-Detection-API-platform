import pytest


@pytest.mark.xfail(reason="registry arrives in Task 3", strict=True)
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body
