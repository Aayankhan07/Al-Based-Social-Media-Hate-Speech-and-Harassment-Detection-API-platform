def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_health_reports_detectors(client):
    assert client.get("/health").json()["detectors"]["text"] == "ok"
