from pydantic import BaseModel, Field

from moderation_api.detectors.base import Label, TargetGroup


class FeedbackRequest(BaseModel):
    request_id: str
    correct_label: Label
    correct_target_groups: list[TargetGroup] | None = None
    note: str | None = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    feedback_id: str
    status: str = "received"
