from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout

from moderation_api.detectors.base import (
    LABELS,
    Detector,
    DetectorInput,
    DetectorOutput,
    Explanation,
)
from moderation_api.settings import Settings

_KNOWN = ("text", "image", "thread")


class DetectorTimeout(Exception):
    pass


class DetectorRegistry:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._detectors: dict[str, Detector] = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="detector")

    def load_all(self) -> None:
        s = self._settings
        if s.text_detector == "stub":
            from moderation_api.detectors.stub import StubTextDetector

            det: Detector = StubTextDetector()
        elif s.text_detector == "onnx":
            from moderation_api.detectors.text_onnx import OnnxTextDetector

            det = OnnxTextDetector(
                s.text_model_path,
                threads=s.onnx_threads,
                model_file=s.text_model_file,
                defer_explanations=s.text_explanations == "deferred",
            )
        else:
            raise ValueError(f"unknown TEXT_DETECTOR={s.text_detector!r}")
        det.load()
        self._detectors["text"] = det
        if s.image_detector == "stub":
            from moderation_api.detectors.image_stub import StubImageDetector

            img: Detector | None = StubImageDetector()
        elif s.image_detector == "clip":
            from moderation_api.detectors.image_clip import ImageClipDetector

            img = ImageClipDetector(
                s.image_model_path,
                text_detector=self._detectors["text"],
                threads=s.onnx_threads,
                defer_explanations=s.text_explanations == "deferred",
            )
        elif s.image_detector == "none":
            img = None
        else:
            raise ValueError(f"unknown IMAGE_DETECTOR={s.image_detector!r}")
        if img is not None:
            img.load()
            self._detectors["image"] = img
        # the thread detector is registered in Phase 4.

    def get(self, name: str) -> Detector:
        return self._detectors[name]

    def has(self, name: str) -> bool:
        return name in self._detectors

    def health(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for name in _KNOWN:
            d = self._detectors.get(name)
            if d is None:
                out[name] = "missing"
            else:
                out[name] = "ok" if d.health() else "error"
        return out

    @staticmethod
    def validate_output(out: DetectorOutput) -> None:
        if set(out.scores) != set(LABELS):
            raise ValueError("scores must contain all four labels")
        if abs(sum(out.scores.values()) - 1.0) >= 0.01:
            raise ValueError("scores must sum to 1")
        if max(out.scores, key=out.scores.get) != out.label:
            raise ValueError("label must be argmax of scores")

    def explain(self, name: str, inp: DetectorInput, out: DetectorOutput) -> Explanation:
        """Explanation for a deferred prediction; detectors without explain() already gave it."""
        explain = getattr(self.get(name), "explain", None)
        return explain(inp, out) if explain else out.explanation

    def run(self, name: str, inp: DetectorInput, timeout_s: float) -> DetectorOutput:
        out = run_with_timeout(self.get(name), inp, timeout_s, pool=self._pool)
        self.validate_output(out)
        return out


def run_with_timeout(
    detector: Detector,
    inp: DetectorInput,
    timeout_s: float,
    pool: ThreadPoolExecutor | None = None,
) -> DetectorOutput:
    own = pool is None
    pool = pool or ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(detector.predict, inp)
    try:
        return fut.result(timeout=timeout_s)
    except FutTimeout as e:
        raise DetectorTimeout(f"{detector.name} exceeded {timeout_s}s") from e
    finally:
        if own:
            pool.shutdown(wait=False, cancel_futures=True)
