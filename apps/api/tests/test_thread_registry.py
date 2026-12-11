import pytest

from moderation_api.detectors.base import DetectorInput, ThreadMessage
from moderation_api.detectors.registry import DetectorRegistry
from moderation_api.settings import Settings


def _reg(**kw) -> DetectorRegistry:
    reg = DetectorRegistry(Settings(_env_file=None, text_detector="stub", **kw))
    reg.load_all()
    return reg


@pytest.mark.parametrize("kind", ["v1", "stub"])
def test_thread_detector_registered(kind):
    reg = _reg(thread_detector=kind)
    assert reg.health()["thread"] == "ok"
    assert reg.get("thread").version == "thread-v1+text-stub-0.0.1"


def test_thread_detector_off_by_default():
    assert _reg().health()["thread"] == "missing"


def test_unknown_thread_detector():
    with pytest.raises(ValueError, match="THREAD_DETECTOR"):
        _reg(thread_detector="gru")


def test_thread_timeout_default():
    assert Settings(_env_file=None).thread_detector_timeout_s == 15.0


def test_registry_run_validates_thread_output():
    reg = _reg(thread_detector="v1")
    msgs = [
        ThreadMessage(id="m1", author_id="u1", text="hi"),
        ThreadMessage(id="m2", author_id="u2", text="you stubharass", reply_to="m1"),
    ]
    out = reg.run("thread", DetectorInput(messages=msgs), 5.0)
    assert out.label == "harassment"  # single_incident: 0.9 * 0.7 = 0.63
