import threading
import time

import pytest

from moderation_api.detectors.base import DetectorInput
from moderation_api.detectors.registry import DetectorRegistry, DetectorTimeout
from moderation_api.detectors.stub import StubTextDetector
from moderation_api.settings import Settings


class _Hung(StubTextDetector):
    def __init__(self, release: threading.Event):
        super().__init__()
        self._release = release

    def predict(self, inp):
        self._release.wait(10)
        return super().predict(inp)


def test_hung_image_calls_do_not_starve_text():
    reg = DetectorRegistry(Settings(_env_file=None, text_detector="stub"))
    reg.load_all()
    release = threading.Event()
    reg._detectors["image"] = _Hung(release)
    try:
        for _ in range(4):
            with pytest.raises(DetectorTimeout):
                reg.run("image", DetectorInput(text="x"), 0.05)
        t0 = time.perf_counter()
        out = reg.run("text", DetectorInput(text="hello", normalized_text="hello"), 1.0)
        assert out.label
        assert time.perf_counter() - t0 < 0.5
    finally:
        release.set()
