import pytest

from moderation_api.detectors.base import DetectorOutput, Explanation, Span

SCORES_HATE = {"hate": 0.9, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1}
SCORES_NEUTRAL = {"hate": 0.01, "offensive": 0.01, "harassment": 0.01, "neutral": 0.97}


class DeferringDetector:
    """Flags texts containing 'bad'; explanations are computed later by explain()."""

    name = "text"
    version = "text-defer-test"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.explained: list[str] = []

    def load(self) -> None: ...

    def health(self) -> bool:
        return True

    def predict(self, inp):
        text = inp.text or ""
        if "bad" in text:
            return DetectorOutput(
                label="hate",
                scores=SCORES_HATE,
                explanation=Explanation(method="pending", normalized_text=text),
                model_version=self.version,
            )
        return DetectorOutput(
            label="neutral",
            scores=SCORES_NEUTRAL,
            explanation=Explanation(method="none", normalized_text=text),
            model_version=self.version,
        )

    def predict_batch(self, inps):
        return [self.predict(i) for i in inps]

    def explain(self, inp, out):
        if self.fail:
            raise RuntimeError("explainer crashed")
        self.explained.append(inp.text)
        start = inp.text.index("bad")
        span = Span(start=start, end=start + 3, text="bad", weight=1.0)
        return Explanation(method="occlusion", spans=[span], normalized_text=inp.normalized_text)


@pytest.fixture
def deferring(app):
    det = DeferringDetector()
    app.state.registry._detectors["text"] = det
    return det


def _moderate(client, auth, text):
    r = client.post("/v1/moderate/text", json={"text": text}, headers=auth)
    assert r.status_code == 200
    return r.json()


def test_flagged_text_answers_with_pending_explanation(client, auth, deferring):
    body = _moderate(client, auth, "you are bad")
    assert body["decision"]["label"] == "hate"
    assert body["explanation"]["method"] == "pending"
    assert body["explanation"]["spans"] == []


def test_explanation_is_ready_after_the_response(client, auth, deferring, db):
    from moderation_api.db.models import RequestRecord

    rid = _moderate(client, auth, "you are bad")["request_id"]
    r = client.get(f"/v1/requests/{rid}/explanation", headers=auth)
    assert r.status_code == 200
    b = r.json()
    assert b["request_id"] == rid and b["model_version"] == "text-defer-test"
    assert b["status"] == "ready"
    assert b["explanation"]["method"] == "occlusion"
    assert b["explanation"]["spans"][0] == {"start": 8, "end": 11, "text": "bad", "weight": 1.0}
    db.expire_all()
    assert db.get(RequestRecord, rid).explanation["method"] == "occlusion"


def test_neutral_text_is_ready_immediately(client, auth, deferring):
    body = _moderate(client, auth, "hello there")
    assert body["explanation"]["method"] == "none"
    r = client.get(f"/v1/requests/{body['request_id']}/explanation", headers=auth).json()
    assert r["status"] == "ready" and r["explanation"]["method"] == "none"
    assert deferring.explained == []


def test_explainer_failure_is_reported(client, auth, app):
    app.state.registry._detectors["text"] = DeferringDetector(fail=True)
    rid = _moderate(client, auth, "you are bad")["request_id"]
    r = client.get(f"/v1/requests/{rid}/explanation", headers=auth).json()
    assert r["status"] == "failed" and r["explanation"]["spans"] == []


def test_explanation_of_unknown_request_is_404(client, auth):
    r = client.get("/v1/requests/req_nope/explanation", headers=auth)
    assert r.status_code == 404 and r.json()["type"].endswith("/not_found")


def test_explanation_of_another_keys_request_is_404(client, auth, db, deferring):
    from moderation_api.auth import generate_key
    from moderation_api.db.models import ApiKey

    rid = _moderate(client, auth, "you are bad")["request_id"]
    key, prefix, h = generate_key("test")
    db.add(ApiKey(id="key_other", user_id="u_test", name="o", environment="test",
                  prefix=prefix, key_hash=h))  # fmt: skip
    db.commit()
    r = client.get(f"/v1/requests/{rid}/explanation", headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 404


def test_explanation_requires_a_key(client):
    assert client.get("/v1/requests/req_x/explanation").status_code == 401


def test_registry_explain_falls_back_to_stored_explanation():
    from moderation_api.detectors.base import DetectorInput
    from moderation_api.detectors.registry import DetectorRegistry
    from moderation_api.settings import Settings

    reg = DetectorRegistry(Settings(_env_file=None))
    reg.load_all()  # stub detector has no explain()
    out = reg.run("text", DetectorInput(text="x stubhate", normalized_text="x stubhate"), 5)
    assert reg.explain("text", DetectorInput(text="x stubhate"), out) == out.explanation
