from moderation_api.ratelimit import TokenBucketLimiter


def test_bucket_allows_then_blocks():
    t = [0.0]
    lim = TokenBucketLimiter(clock=lambda: t[0])
    for i in range(3):
        ok, remaining, _ = lim.check("k", per_min=3)
        assert ok and remaining == 2 - i
    ok, remaining, retry = lim.check("k", per_min=3)
    assert not ok and remaining == 0 and retry >= 1
    t[0] += 20.0  # one token refills every 20 s at 3/min
    assert lim.check("k", per_min=3)[0]


def test_429_and_headers(client, auth, db):
    from moderation_api.db.models import ApiKey

    k = db.query(ApiKey).one()
    k.rate_limit_per_min = 2
    db.commit()
    r1 = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
    assert r1.headers["X-RateLimit-Limit"] == "2" and r1.headers["X-RateLimit-Remaining"] == "1"
    client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
    r3 = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
    assert r3.status_code == 429
    assert r3.json()["type"].endswith("/rate_limited")
    assert int(r3.headers["Retry-After"]) >= 1
