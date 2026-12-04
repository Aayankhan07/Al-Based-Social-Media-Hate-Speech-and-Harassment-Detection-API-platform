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
