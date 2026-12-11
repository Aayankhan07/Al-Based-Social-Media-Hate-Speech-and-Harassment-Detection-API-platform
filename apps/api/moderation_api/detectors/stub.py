import re

from moderation_api.detectors.base import (
    DetectorInput,
    DetectorOutput,
    Explanation,
    Label,
    Span,
)

_TRIGGERS: dict[str, Label] = {
    "stubhate": "hate",
    "stubharass": "harassment",
    "stuboffend": "offensive",
}


class StubTextDetector:
    name = "text"
    version = "text-stub-0.0.1"

    def __init__(self, version: str | None = None) -> None:
        self._loaded = False
        if version:
            self.version = version

    def load(self) -> None:
        self._loaded = True

    def health(self) -> bool:
        return self._loaded

    def predict(self, inp: DetectorInput) -> DetectorOutput:
        text = inp.text or ""
        for word, label in _TRIGGERS.items():
            m = re.search(re.escape(word), text, flags=re.IGNORECASE)
            if m:
                scores = {"hate": 0.0, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1}
                scores[label] = 0.9
                span = Span(start=m.start(), end=m.end(), text=m.group(0), weight=1.0)
                return DetectorOutput(
                    label=label,
                    scores=scores,
                    target_groups=["other"] if label == "hate" else [],
                    explanation=Explanation(method="stub", spans=[span], normalized_text=text),
                    model_version=self.version,
                    language=inp.language,
                )
        return DetectorOutput(
            label="neutral",
            scores={"hate": 0.01, "offensive": 0.01, "harassment": 0.01, "neutral": 0.97},
            explanation=Explanation(method="none", normalized_text=text),
            model_version=self.version,
            language=inp.language,
        )

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        return [self.predict(i) for i in inps]
