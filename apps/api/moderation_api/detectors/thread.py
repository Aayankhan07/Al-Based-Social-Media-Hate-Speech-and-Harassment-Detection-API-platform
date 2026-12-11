"""v1 thread detector (docs/spec/06-thread-detector.md): the registered text detector scores
every message, then thread_graph turns the scores into a thread decision. No model of its own.
"""

from collections.abc import Callable

from pydantic import BaseModel

from moderation_api.detectors.base import (
    Detector,
    DetectorInput,
    DetectorOutput,
    Explanation,
)
from moderation_api.detectors.thread_graph import analyse_thread
from moderation_api.normalize import normalize


class MessageResult(BaseModel):
    id: str
    language: str
    normalized_text: str
    output: DetectorOutput


def _settled(out: DetectorOutput) -> DetectorOutput:
    """DECISION: deferred explanations are not computed for thread messages (one request row
    holds one explanation); they are reported as method "skipped"."""
    if out.explanation.method != "pending":
        return out
    expl = Explanation(method="skipped", normalized_text=out.explanation.normalized_text)
    return out.model_copy(update={"explanation": expl})


class ThreadV1Detector:
    name = "thread"

    def __init__(
        self,
        text_detector: Detector,
        detect_language: Callable[[str], str],
        batch_size: int = 32,
    ) -> None:
        self.text = text_detector
        self.detect_language = detect_language
        self.batch_size = batch_size
        self.version = ""
        self._loaded = False

    def load(self) -> None:
        self.version = f"thread-v1+{self.text.version}"
        self._loaded = True

    def health(self) -> bool:
        return self._loaded and self.text.health()

    def predict(self, inp: DetectorInput) -> DetectorOutput:
        msgs = inp.messages or []
        if len(msgs) < 2:
            raise ValueError("a thread needs at least 2 messages")
        inps: list[DetectorInput] = []
        for m in msgs:
            norm = normalize(m.text)
            lang = inp.language or self.detect_language(norm)
            inps.append(DetectorInput(text=m.text, normalized_text=norm, language=lang))
        outs: list[DetectorOutput] = []
        for i in range(0, len(inps), self.batch_size):
            outs.extend(self.text.predict_batch(inps[i : i + self.batch_size]))
        outs = [_settled(o) for o in outs]
        names = (inp.context or {}).get("display_names") or {}
        result = analyse_thread(msgs, outs, names)
        s = result.harassment_score
        return DetectorOutput(
            # DECISION (spec 06 note): thread label is harassment only when the score is >= 0.5.
            label="harassment" if s >= 0.5 else "neutral",
            scores={"hate": 0.0, "offensive": 0.0, "harassment": s, "neutral": 1.0 - s},
            explanation=Explanation(method="thread"),
            model_version=self.version,
            language=inp.language,
            extra={
                "thread": result,
                "messages": [
                    MessageResult(
                        id=m.id,
                        language=i.language or "en",
                        normalized_text=i.normalized_text or "",
                        output=o,
                    )
                    for m, i, o in zip(msgs, inps, outs, strict=True)
                ],
            },
        )

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        return [self.predict(i) for i in inps]
