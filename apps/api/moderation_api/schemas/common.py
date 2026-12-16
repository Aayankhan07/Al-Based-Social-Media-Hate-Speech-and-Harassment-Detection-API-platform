from pydantic import BaseModel, Field

from moderation_api.detectors.base import Label, TargetGroup
from moderation_api.policy import Action, Category, Severity


class SpanOut(BaseModel):
    start: int
    end: int
    text: str
    weight: float


class RegionOut(BaseModel):
    x: float
    y: float
    w: float
    h: float
    weight: float


class ExplanationOut(BaseModel):
    method: str
    spans: list[SpanOut] = Field(default_factory=list)
    regions: list[RegionOut] = Field(default_factory=list)
    normalized_text: str | None = None


class Decision(BaseModel):
    label: Label
    scores: dict[Label, float]
    confidence: float
    target_groups: list[TargetGroup]
    policy_category: Category
    severity: Severity
    recommended_action: Action
    needs_review: bool
    # Rules that changed or decided the outcome, and the listed words found (spec 09).
    rules_applied: list[str] = Field(default_factory=list)
    matched_words: list[str] = Field(default_factory=list)
