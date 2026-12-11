import pytest

from moderation_api.detectors.base import (
    DetectorInput,
    DetectorOutput,
    Explanation,
    ThreadMessage,
)
from moderation_api.detectors.registry import DetectorRegistry
from moderation_api.detectors.stub import StubTextDetector
from moderation_api.detectors.thread import ThreadV1Detector
from moderation_api.langid import detect_language


class FakeText:
    name = "text"
    version = "text-fake"

    def __init__(self, method: str = "none") -> None:
        self.method = method
        self.batches: list[int] = []

    def load(self) -> None: ...

    def health(self) -> bool:
        return True

    def predict_batch(self, inps):
        self.batches.append(len(inps))
        return [
            DetectorOutput(
                label="harassment",
                scores={"hate": 0.0, "offensive": 0.0, "harassment": 0.9, "neutral": 0.1},
                explanation=Explanation(method=self.method, normalized_text=i.normalized_text),
                model_version=self.version,
                language=i.language,
            )
            for i in inps
        ]

    def predict(self, inp):
        return self.predict_batch([inp])[0]


def _det(text=None, **kw) -> ThreadV1Detector:
    t = text or StubTextDetector()
    t.load()
    d = ThreadV1Detector(t, detect_language, **kw)
    d.load()
    return d


def _msgs(*rows) -> list[ThreadMessage]:
    return [
        ThreadMessage(id=f"m{i}", author_id=a, text=t, reply_to=r)
        for i, (a, t, r) in enumerate(rows, start=1)
    ]


THREAD = _msgs(
    ("u1", "hello everyone", None),
    ("u2", "you stubharass", "m1"),
    ("u3", "nice weather", "m1"),
    ("u2", "stubharass again", "m1"),
    ("u2", "still stubharass", "m1"),
)


def test_version_and_health():
    d = _det()
    assert d.name == "thread"
    assert d.version == "thread-v1+text-stub-0.0.1"
    assert d.health()


def test_predict_scores_every_message_and_finds_the_pattern():
    out = _det().predict(DetectorInput(messages=THREAD))
    DetectorRegistry.validate_output(out)
    assert out.label == "harassment"
    assert out.model_version == "thread-v1+text-stub-0.0.1"
    res = out.extra["thread"]
    assert res.pattern == "repeated_targeting"
    assert res.offenders[0].author_id == "u2"
    msgs = out.extra["messages"]
    assert [m.id for m in msgs] == ["m1", "m2", "m3", "m4", "m5"]
    assert [m.output.label for m in msgs] == ["neutral", "harassment", "neutral"] + [
        "harassment"
    ] * 2
    assert msgs[0].language == "en"
    assert msgs[1].normalized_text == "you stubharass"


def test_neutral_thread_is_neutral():
    out = _det().predict(DetectorInput(messages=_msgs(("u1", "hi", None), ("u2", "hey", "m1"))))
    DetectorRegistry.validate_output(out)
    assert out.label == "neutral"
    assert out.scores["harassment"] < 0.5


def test_language_override_applies_to_every_message():
    out = _det().predict(DetectorInput(messages=THREAD, language="ur"))
    assert {m.language for m in out.extra["messages"]} == {"ur"}


def test_batches_and_pending_explanations():
    fake = FakeText(method="pending")
    out = _det(fake, batch_size=2).predict(DetectorInput(messages=THREAD))
    assert fake.batches == [2, 2, 1]
    assert {m.output.explanation.method for m in out.extra["messages"]} == {"skipped"}


def test_display_names_from_context():
    msgs = _msgs(("u1", "hello", None), ("u3", "hi", None), ("u2", "@Ali stubharass", None))
    out = _det().predict(DetectorInput(messages=msgs, context={"display_names": {"Ali": "u1"}}))
    edges = {(e.source, e.target) for e in out.extra["thread"].edges}
    assert ("u2", "u1") in edges


def test_needs_two_messages():
    with pytest.raises(ValueError):
        _det().predict(DetectorInput(messages=THREAD[:1]))


def test_predict_batch():
    outs = _det().predict_batch([DetectorInput(messages=THREAD)] * 2)
    assert [o.label for o in outs] == ["harassment", "harassment"]
