import pytest

from moderation_api.detectors.base import LABELS, DetectorInput
from moderation_api.detectors.registry import DetectorRegistry, DetectorTimeout, run_with_timeout
from moderation_api.detectors.stub import StubTextDetector
from moderation_api.settings import Settings


def test_stub_neutral():
    d = StubTextDetector()
    d.load()
    out = d.predict(DetectorInput(text="hello there", normalized_text="hello there"))
    assert out.label == "neutral"
    assert set(out.scores) == set(LABELS)
    assert abs(sum(out.scores.values()) - 1) < 0.01
    assert out.model_version == "text-stub-0.0.1"
    assert out.explanation.spans == []


def test_stub_hate_span():
    d = StubTextDetector()
    d.load()
    out = d.predict(
        DetectorInput(text="you stubhate people", normalized_text="you stubhate people")
    )
    assert out.label == "hate"
    assert out.scores["hate"] == 0.9
    assert out.explanation.spans[0].text == "stubhate"
    assert out.explanation.spans[0].start == 4
    assert out.explanation.spans[0].end == 12


def test_registry_loads_stub():
    reg = DetectorRegistry(Settings(_env_file=None, text_detector="stub"))
    reg.load_all()
    assert reg.get("text").version == "text-stub-0.0.1"
    assert reg.health() == {"text": "ok", "image": "missing", "thread": "missing"}


def test_registry_unknown():
    reg = DetectorRegistry(Settings(_env_file=None, text_detector="nope"))
    with pytest.raises(ValueError):
        reg.load_all()


def test_validate_output_rejects_bad_sum():
    from moderation_api.detectors.base import DetectorOutput, Explanation

    reg = DetectorRegistry(Settings(_env_file=None))
    bad = DetectorOutput(
        label="hate",
        scores={"hate": 0.9, "offensive": 0.9, "harassment": 0.0, "neutral": 0.0},
        explanation=Explanation(method="none"),
        model_version="x",
    )
    with pytest.raises(ValueError):
        reg.validate_output(bad)


def test_run_with_timeout():
    class Slow:
        name = "text"
        version = "slow"

        def load(self): ...

        def predict(self, inp):
            import time

            time.sleep(0.3)
            return StubTextDetector().predict(inp)

        def predict_batch(self, inps):
            return [self.predict(i) for i in inps]

        def health(self):
            return True

    with pytest.raises(DetectorTimeout):
        run_with_timeout(Slow(), DetectorInput(text="x", normalized_text="x"), timeout_s=0.05)
