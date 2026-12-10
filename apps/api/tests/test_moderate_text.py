def test_text_neutral(client, auth):
    r = client.post("/v1/moderate/text", json={"text": "hello friend"}, headers=auth)
    assert r.status_code == 200
    b = r.json()
    assert b["request_id"].startswith("req_")
    assert b["model_version"] == "text-stub-0.0.1"
    assert b["language_detected"] == "en"
    d = b["decision"]
    assert d["label"] == "neutral"
    assert d["recommended_action"] == "allow"
    assert d["severity"] == "none"
    assert d["confidence"] == d["scores"]["neutral"]
    assert b["explanation"]["method"] == "none"
    assert isinstance(b["latency_ms"], int)
    assert b["created_at"].endswith("Z")


def test_text_hate_with_span(client, auth):
    r = client.post(
        "/v1/moderate/text", json={"text": "you stubhate people", "language": "en"}, headers=auth
    )
    b = r.json()
    assert b["decision"]["label"] == "hate"
    assert b["decision"]["severity"] == "critical"
    assert b["decision"]["recommended_action"] == "remove"
    assert b["decision"]["needs_review"] is True
    assert b["explanation"]["spans"][0]["text"] == "stubhate"


def test_language_passthrough(client, auth):
    r = client.post(
        "/v1/moderate/text", json={"text": "salam", "language": "ur-Latn"}, headers=auth
    )
    assert r.json()["language_detected"] == "ur-Latn"


def test_language_detected_on_normalised_text(client, auth):
    # "nahin" folds to "nahi": two Roman Urdu stop words appear only after normalisation.
    r = client.post("/v1/moderate/text", json={"text": "woh nahin"}, headers=auth)
    assert r.json()["language_detected"] == "ur-Latn"


def test_implicit_threat_goes_to_review(client, auth):
    r = client.post(
        "/v1/moderate/text",
        json={"text": "I know where you live, watch yourself."},
        headers=auth,
    )
    d = r.json()["decision"]
    assert d["label"] == "neutral" and d["policy_category"] == "threat"
    assert d["recommended_action"] == "escalate" and d["needs_review"] is True
