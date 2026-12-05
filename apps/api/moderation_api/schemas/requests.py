from typing import Literal

from pydantic import BaseModel

from moderation_api.schemas.common import ExplanationOut


class ExplanationStatus(BaseModel):
    request_id: str
    model_version: str
    status: Literal["pending", "ready", "failed"]
    explanation: ExplanationOut
