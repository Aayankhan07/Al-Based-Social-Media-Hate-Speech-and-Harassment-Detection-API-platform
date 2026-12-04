def test_usage_counts(client, auth):
    for t in ["hi", "stubhate", "stuboffend"]:
        client.post("/v1/moderate/text", json={"text": t}, headers=auth)
    r = client.get("/v1/usage", headers=auth)
    assert r.status_code == 200
    b = r.json()
    assert b["total"] == 3 and b["key_prefix"].startswith("mk_test_")
    assert "from" in b and "to" in b
    day = b["days"][0]
    assert day["by_endpoint"]["text"] == 3
    assert day["by_label"] == {"hate": 1, "offensive": 1, "harassment": 0, "neutral": 1}


def test_usage_requires_key(client):
    assert client.get("/v1/usage").status_code == 401
