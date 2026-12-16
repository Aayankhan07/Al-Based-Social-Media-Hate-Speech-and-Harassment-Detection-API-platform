from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from moderation_api.policy import Action, Severity
from moderation_api.schemas.common import Decision, ExplanationOut

LANGUAGES = ("auto", "en", "ur", "ur-Latn")


class TextModerationRequest(BaseModel):
    text: str = Field(min_length=1)
    language: str = "auto"
    context: dict | None = None


class TextModerationResponse(BaseModel):
    request_id: str
    model_version: str
    language_detected: str
    decision: Decision
    explanation: ExplanationOut
    warning: str | None = None
    latency_ms: int
    created_at: str


class ImageModerationJson(BaseModel):
    image_base64: str
    caption: str | None = Field(default=None, max_length=2000)
    language: str = "auto"


class ImageModerationResponse(TextModerationResponse):
    ocr_text: str


class ThreadMessageIn(BaseModel):
    id: str = Field(min_length=1)
    author_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    reply_to: str | None = None
    timestamp: str | None = None

    @field_validator("timestamp")
    @classmethod
    def _iso(cls, v: str | None) -> str | None:
        if v is not None:
            datetime.fromisoformat(v)  # ValueError -> 400 validation_error
        return v


class ThreadModerationRequest(BaseModel):
    # The upper bound (MAX_THREAD_MESSAGES) is checked in the router: it is a 413, not a 400.
    messages: list[ThreadMessageIn] = Field(min_length=2)
    language: str = "auto"
    context: dict | None = None


class ThreadMessageResult(BaseModel):
    id: str
    language_detected: str
    decision: Decision
    explanation: ExplanationOut


class ThreadAuthorOut(BaseModel):
    author_id: str
    score: float
    message_ids: list[str]


class ThreadEdgeOut(BaseModel):
    source: str
    target: str
    weight: float
    count: int
    message_ids: list[str]


class ThreadSummary(BaseModel):
    harassment_score: float
    severity: Severity
    recommended_action: Action
    targets: list[ThreadAuthorOut]
    offenders: list[ThreadAuthorOut]
    pattern: Literal["none", "single_incident", "repeated_targeting", "pile_on"]
    edges: list[ThreadEdgeOut] = Field(default_factory=list)


class ThreadModerationResponse(BaseModel):
    request_id: str
    model_version: str
    messages: list[ThreadMessageResult]
    thread: ThreadSummary
    latency_ms: int
    created_at: str
