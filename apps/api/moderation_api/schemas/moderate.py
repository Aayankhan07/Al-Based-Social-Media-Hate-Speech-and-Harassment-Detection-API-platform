from pydantic import BaseModel, Field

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
    latency_ms: int
    created_at: str
