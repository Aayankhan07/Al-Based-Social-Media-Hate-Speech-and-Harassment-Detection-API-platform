import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout
from time import perf_counter

from moderation_api.detectors.base import (
    LABELS,
    Detector,
    DetectorInput,
    DetectorOutput,
    Explanation,
)
from moderation_api.detectors.image_utils import InvalidImage
from moderation_api.settings import Settings

_KNOWN = ("text", "image", "thread")
SHADOW_STUB_VERSION = "text-stub-shadow-0.0.2"


class DetectorTimeout(Exception):
    pass


class DetectorUnavailable(Exception):
    """A detector could not be reached or answered with an error (→ 503)."""


class DetectorRegistry:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._detectors: dict[str, Detector] = {}
        self._shadows: dict[str, Detector] = {}
        # One pool per detector name: hung image calls must not queue text calls behind them.
        self._pools: dict[str, ThreadPoolExecutor] = {}
        self._pools_lock = threading.Lock()

    def _pool_for(self, name: str) -> ThreadPoolExecutor:
        with self._pools_lock:
            pool = self._pools.get(name)
            if pool is None:
                pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix=f"detector-{name}")
                self._pools[name] = pool
            return pool

    def load_all(self) -> None:
        s = self._settings
        det = self._text_detector(s.text_detector, s.text_model_path)
        det.load()
        self._detectors["text"] = det
        if s.image_detector_url:
            # DECISION: the URL wins over IMAGE_DETECTOR (spec 11: HttpDetector when URL set).
            from moderation_api.detectors.http import HttpDetector

            img: Detector | None = HttpDetector(
                "image",
                s.image_detector_url,
                timeout_s=s.image_detector_timeout_s,
                token=s.detector_shared_token,
            )
        elif s.image_detector == "stub":
            from moderation_api.detectors.image_stub import StubImageDetector

            img = StubImageDetector()
        elif s.image_detector == "clip":
            from moderation_api.detectors.image_clip import ImageClipDetector
            from moderation_api.langid import build_langid

            img = ImageClipDetector(
                s.image_model_path,
                text_detector=self._detectors["text"],
                threads=s.onnx_threads,
                defer_explanations=s.text_explanations == "deferred",
                device=s.image_device,
                detect_language=build_langid(s).detect,
            )
        elif s.image_detector == "none":
            img = None
        else:
            raise ValueError(f"unknown IMAGE_DETECTOR={s.image_detector!r}")
        if img is not None:
            img.load()
            self._detectors["image"] = img
        if s.thread_detector in ("v1", "stub"):
            # DECISION: v1 has no artifact of its own, so "stub" (spec 04) is the same rules;
            # with TEXT_DETECTOR=stub it is fully deterministic.
            from moderation_api.detectors.thread import ThreadV1Detector
            from moderation_api.langid import build_langid

            thr: Detector = ThreadV1Detector(self._detectors["text"], build_langid(s).detect)
            thr.load()
            self._detectors["thread"] = thr
        elif s.thread_detector != "none":
            raise ValueError(f"unknown THREAD_DETECTOR={s.thread_detector!r}")
        if s.shadow_text_detector != "none":
            shadow = self._text_detector(
                s.shadow_text_detector, s.shadow_text_model_path, shadow=True
            )
            shadow.load()
            self._shadows["text"] = shadow

    def _text_detector(self, kind: str, path: str, *, shadow: bool = False) -> Detector:
        s = self._settings
        if kind == "stub":
            from moderation_api.detectors.stub import StubTextDetector

            return StubTextDetector(version=SHADOW_STUB_VERSION if shadow else None)
        if kind == "onnx":
            from moderation_api.detectors.text_onnx import OnnxTextDetector

            return OnnxTextDetector(
                path,
                threads=s.onnx_threads,
                model_file=s.text_model_file,
                # A shadow never computes explanations: nobody reads them.
                defer_explanations=shadow or s.text_explanations == "deferred",
            )
        prefix = "SHADOW_TEXT_DETECTOR" if shadow else "TEXT_DETECTOR"
        raise ValueError(f"unknown {prefix}={kind!r}")

    def shadow(self, name: str) -> Detector | None:
        return self._shadows.get(name)

    def versions(self) -> dict[str, str]:
        return {name: d.version for name, d in self._detectors.items()}

    def shadow_versions(self) -> dict[str, str]:
        return {name: d.version for name, d in self._shadows.items()}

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
        # Imported here: ml installs this package without its dependencies and imports detectors.
        from moderation_api.observability import DETECTOR_ERRORS, DETECTOR_LATENCY

        t0 = perf_counter()
        try:
            out = run_with_timeout(self.get(name), inp, timeout_s, pool=self._pool_for(name))
            self.validate_output(out)
            return out
        except InvalidImage:
            raise  # the client's file, not a detector failure
        except Exception:
            DETECTOR_ERRORS.labels(name).inc()
            raise
        finally:
            DETECTOR_LATENCY.labels(name).observe(perf_counter() - t0)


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
