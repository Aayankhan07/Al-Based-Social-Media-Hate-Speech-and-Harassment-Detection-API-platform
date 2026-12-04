from typing import Literal

from pydantic import BaseModel, Field


class KeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    environment: Literal["live", "test"] = "test"


class KeyCreated(BaseModel):
    id: str
    name: str
    prefix: str
    key: str
    created_at: str


class KeyOut(BaseModel):
    id: str
    name: str
    prefix: str
    environment: str
    created_at: str
    revoked_at: str | None
