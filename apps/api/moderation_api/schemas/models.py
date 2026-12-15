from typing import Literal

from pydantic import BaseModel, Field


class ModelVersionOut(BaseModel):
    id: str
    detector: str
    version: str
    artifact_uri: str
    status: Literal["candidate", "shadow", "active", "retired"]
    metrics: dict
    training_data_hash: str
    created_at: str | None
    activated_at: str | None
    retired_at: str | None


class PromoteIn(BaseModel):
    to: Literal["shadow", "active", "retired"]
    note: str | None = Field(default=None, max_length=500)


class ShadowReportOut(BaseModel):
    version: str
    detector: str
    status: str
    n_predictions: int
    agreement: float | None
    label_distribution: dict[str, dict[str, float]]
    latency_ms: dict[str, int | None]
    review: dict[str, float | int | None]
    min_predictions: int
    min_agreement: float


class ActiveModelOut(BaseModel):
    detector: str
    model_version: str
    activated_at: str | None
    metrics: dict


class ActiveModelsOut(BaseModel):
    models: list[ActiveModelOut]
