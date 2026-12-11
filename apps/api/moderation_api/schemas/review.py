from typing import Literal

from pydantic import BaseModel, Field

from moderation_api.detectors.base import Label, TargetGroup
from moderation_api.schemas.common import Decision, ExplanationOut


class FeedbackOut(BaseModel):
    correct_label: Label
    correct_target_groups: list[TargetGroup] | None
    note: str | None


class ReviewItemOut(BaseModel):
    id: str
    request_id: str
    reason: str
    status: str
    stage: Literal["first", "second"]
    created_at: str | None
    endpoint: str
    model_version: str
    language_detected: str
    input_text: str | None
    decision: Decision
    explanation: ExplanationOut
    feedback: FeedbackOut | None


class ReviewQueue(BaseModel):
    items: list[ReviewItemOut]


class ReviewDecisionIn(BaseModel):
    action: Literal["agree", "overturn", "skip"]
    label: Label | None = None
    target_groups: list[TargetGroup] = []
    note: str | None = Field(default=None, max_length=500)


class ReviewDecisionOut(BaseModel):
    id: str
    status: str
    stage: Literal["first", "second"]
    final_label: Label | None
    final_target_groups: list[TargetGroup] | None
    second_label: Label | None


class ReviewStats(BaseModel):
    pending: int
    awaiting_second: int
    agreed: int
    overturned: int
    skipped: int
    reviewed_since_last_model: int
    retrain_threshold: int
    kappa: float | None
    kappa_n: int
