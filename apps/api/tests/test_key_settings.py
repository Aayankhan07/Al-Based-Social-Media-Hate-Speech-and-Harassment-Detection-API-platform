import pytest

from moderation_api.db.models import ApiKey, AuditLog, RequestRecord


@pytest.fixture
def owner(console_headers, api_key):
    return console_headers("u_test", "developer")


def _patch(client, owner, **body):
    return client.patch("/v1/keys/key_test", json=body, headers=owner)


def _text(client, auth, text):
    r = client.post("/v1/moderate/text", json={"text": text}, headers=auth)
    assert r.status_code == 200, r.text
    return r.json()


def test_defaults_are_listed(client, owner):
    k = client.get("/v1/keys", headers=owner).json()[0]
    assert (k["strictness"], k["block_words"], k["allow_words"]) == ("medium", [], [])


def test_settings_take_effect_at_once_and_are_audited_without_the_words(client, owner, auth, db):
    assert _text(client, auth, "tum bewakoof ho")["decision"]["recommended_action"] == "allow"
    r = _patch(client, owner, block_words=[" Bewakoof ", "bewakoof", ""], strictness="high")
    assert r.status_code == 200, r.text
    assert (r.json()["block_words"], r.json()["strictness"]) == (["Bewakoof"], "high")
    body = _text(client, auth, "tum bewakoof ho")
    assert body["decision"]["recommended_action"] == "flag"
    assert body["decision"]["matched_words"] == ["Bewakoof"]
    assert body["decision"]["rules_applied"] == ["block_words"]
    assert db.get(RequestRecord, body["request_id"]).recommended_action == "flag"
    row = db.query(AuditLog).filter_by(action="key.settings_changed").one()
    assert row.detail == {"strictness": "high", "block_words": 1, "allow_words": 0}


def test_partial_update_keeps_the_rest(client, owner):
    _patch(client, owner, allow_words=["gay"])
    r = _patch(client, owner, strictness="low")
    assert (r.json()["allow_words"], r.json()["strictness"]) == (["gay"], "low")


def test_allowed_word_rechecks_the_rest_of_the_text(client, owner, auth):
    _patch(client, owner, allow_words=["stuboffend"])
    lifted = _text(client, auth, "stuboffend is our band name")["decision"]
    assert (lifted["label"], lifted["recommended_action"]) == ("offensive", "allow")
    assert lifted["rules_applied"] == ["allow_words"]
    still = _text(client, auth, "stuboffend and stubhate")["decision"]
    assert still["recommended_action"] == "remove"


@pytest.mark.parametrize(
    "body",
    [
        {"strictness": "extreme"},
        {"block_words": ["x" * 61]},
        {"block_words": [f"w{i}" for i in range(201)]},
        {"block_words": ["!!!"]},
        {"block_words": ["gay"], "allow_words": ["GAY"]},
    ],
)
def test_invalid_settings(client, owner, body):
    assert _patch(client, owner, **body).status_code == 400


def test_word_in_both_lists_across_two_updates(client, owner):
    assert _patch(client, owner, allow_words=["gay"]).status_code == 200
    assert _patch(client, owner, block_words=["gay"]).status_code == 400


def test_only_the_owner_and_only_live_keys(client, owner, console_headers, db):
    other = console_headers("u_other", "developer")
    assert client.patch("/v1/keys/key_test", json={}, headers=other).status_code == 404
    client.delete("/v1/keys/key_test", headers=owner)
    assert _patch(client, owner, strictness="low").status_code == 404
    db.expire_all()
    assert db.get(ApiKey, "key_test").strictness == "medium"


def test_rules_apply_to_threads(client, owner, auth, settings, app):
    from moderation_api.detectors.thread import ThreadV1Detector
    from moderation_api.langid import detect_language

    det = ThreadV1Detector(app.state.registry.get("text"), detect_language)
    det.load()
    app.state.registry._detectors["thread"] = det
    _patch(client, owner, block_words=["bewakoof"])
    msgs = [
        {"id": "1", "author_id": "a", "text": "hello"},
        {"id": "2", "author_id": "b", "text": "tum bewakoof ho"},
    ]
    r = client.post("/v1/moderate/thread", json={"messages": msgs}, headers=auth).json()
    actions = [m["decision"]["recommended_action"] for m in r["messages"]]
    assert actions == ["allow", "flag"]
    assert r["thread"]["recommended_action"] == "flag"


def test_warning_text(client, auth):
    assert _text(client, auth, "have a nice day")["warning"] is None
    en = _text(client, auth, "you stubhate")["warning"]
    assert en.startswith("This may hurt someone")

    def lang(language):
        r = client.post(
            "/v1/moderate/text", json={"text": "stubhate", "language": language}, headers=auth
        )
        return r.json()["warning"]

    assert len({lang("en"), lang("ur"), lang("ur-Latn")}) == 3
