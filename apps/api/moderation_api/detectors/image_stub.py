import re

from moderation_api.detectors.base import (
    DetectorInput,
    DetectorOutput,
    Explanation,
    Region,
    Span,
)

_TRIGGER = re.compile("stubhate", re.IGNORECASE)


class StubImageDetector:
    """Deterministic image detector for tests and the console E2E suite."""

    name = "image"
    version = "image-stub-0.0.1"

    def __init__(self) -> None:
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def health(self) -> bool:
        return self._loaded

    def predict(self, inp: DetectorInput) -> DetectorOutput:
        caption = inp.caption or ""
        m = _TRIGGER.search(caption)
        hit = m is not None or b"stubhate" in (inp.image or b"").lower()
        if not hit:
            return DetectorOutput(
                label="neutral",
                scores={"hate": 0.01, "offensive": 0.01, "harassment": 0.01, "neutral": 0.97},
                explanation=Explanation(method="none", normalized_text=caption),
                model_version=self.version,
                extra={"ocr_text": ""},
            )
        spans = [Span(start=m.start(), end=m.end(), text=m.group(0), weight=1.0)] if m else []
        return DetectorOutput(
            label="hate",
            scores={"hate": 0.9, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1},
            target_groups=["other"],
            explanation=Explanation(
                method="stub",
                spans=spans,
                regions=[Region(x=0.1, y=0.1, w=0.5, h=0.5, weight=1.0)],
                normalized_text=caption,
            ),
            model_version=self.version,
            extra={"ocr_text": ""},
        )

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        return [self.predict(i) for i in inps]
