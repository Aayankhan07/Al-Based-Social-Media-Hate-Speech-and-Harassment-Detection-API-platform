from moderation_api.db.models import ApiKey, RequestRecord, User


def test_create_key_and_request(db):
    u = User(id="u_test", email="t@example.com", role="developer")
    k = ApiKey(
        id="key_1",
        user_id=u.id,
        name="dev",
        environment="test",
        prefix="mk_test_abc",
        key_hash="x" * 64,
    )
    db.add_all([u, k])
    db.commit()
    r = RequestRecord(
        id="req_1",
        api_key_id=k.id,
        endpoint="text",
        model_version="v",
        language_requested="auto",
        language_detected="en",
        label="neutral",
        scores={"neutral": 1.0},
        confidence=1.0,
        target_groups=[],
        policy_category="none",
        severity="none",
        recommended_action="allow",
        needs_review=False,
        explanation={},
        input_hash="h",
        latency_ms=1,
    )
    db.add(r)
    db.commit()
    assert db.get(RequestRecord, "req_1").api_key.prefix == "mk_test_abc"
    assert k.rate_limit_per_min == 60 and k.store_inputs is True


def test_phase6_tables_roundtrip(db):
    from datetime import date

    from moderation_api.db.models import MetricsHistory, RateLimitBucket, UsageDaily

    db.add(
        UsageDaily(
            api_key_id="key_x", date=date(2026, 12, 9), endpoint="text", label="hate", count=3
        )
    )
    db.add(RateLimitBucket(key_id="key_x", tokens=59.0, updated_s=1000.5))
    db.add(
        MetricsHistory(
            id="mh_1",
            detector="text",
            model_version="v1",
            metric="drift_macro_f1",
            value=0.71,
            n=100,
            sample_date=date(2026, 12, 9),
            detail={"accuracy": 0.8},
        )
    )
    db.commit()
    assert db.get(UsageDaily, ("key_x", date(2026, 12, 9), "text", "hate")).count == 3
    bucket = db.get(RateLimitBucket, "key_x")
    assert bucket.tokens == 59.0 and bucket.allowed is True
    assert db.get(MetricsHistory, "mh_1").detail == {"accuracy": 0.8}
