from typing import Literal, Protocol

from pydantic import BaseModel, Field

Label = Literal["hate", "offensive", "harassment", "neutral"]
LABELS: tuple[Label, ...] = ("hate", "offensive", "harassment", "neutral")

TargetGroup = Literal[
    "religion",
    "ethnicity",
    "nationality",
    "gender",
    "sexual_orientation",
    "disability",
    "caste",
    "political",
    "other",
]


class Span(BaseModel):
    start: int
    end: int
    text: str
    weight: float = Field(ge=0.0, le=1.0)


class Region(BaseModel):
    x: float
    y: float
    w: float
    h: float
    weight: float = Field(ge=0.0, le=1.0)


class Explanation(BaseModel):
    method: str
    spans: list[Span] = []
    regions: list[Region] = []
    normalized_text: str | None = None


class ThreadMessage(BaseModel):
    id: str
    author_id: str
    text: str
    reply_to: str | None = None
    timestamp: str | None = None


class DetectorInput(BaseModel):
    text: str | None = None
    normalized_text: str | None = None
    language: str | None = None
    image: bytes | None = None
    caption: str | None = None
    messages: list[ThreadMessage] | None = None
    context: dict | None = None  # thread detector: {"display_names": {name: author_id}}


class DetectorOutput(BaseModel):
    label: Label
    scores: dict[Label, float]
    target_groups: list[TargetGroup] = []
    explanation: Explanation
    model_version: str
    language: str | None = None
    extra: dict = {}


class Detector(Protocol):
    name: str
    version: str

    def load(self) -> None: ...
    def predict(self, inp: DetectorInput) -> DetectorOutput: ...
    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]: ...
    def health(self) -> bool: ...
