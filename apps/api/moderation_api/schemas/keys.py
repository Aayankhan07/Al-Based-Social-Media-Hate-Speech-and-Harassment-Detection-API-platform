from typing import Literal

from pydantic import BaseModel, Field, field_validator

from moderation_api.services.rules import word_key

MAX_WORDS = 200
MAX_WORD_CHARS = 60
Strictness = Literal["low", "medium", "high"]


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
    strictness: Strictness
    block_words: list[str]
    allow_words: list[str]


class KeySettings(BaseModel):
    """Every field is optional; a missing one keeps its value."""

    strictness: Strictness | None = None
    block_words: list[str] | None = None
    allow_words: list[str] | None = None

    @field_validator("block_words", "allow_words")
    @classmethod
    def _clean(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        seen: dict[str, str] = {}
        for word in (w.strip() for w in v):
            if not word:
                continue
            if len(word) > MAX_WORD_CHARS:
                raise ValueError(f"a word is longer than {MAX_WORD_CHARS} characters")
            key = word_key(word)
            if not any(c.isalnum() for c in key):
                raise ValueError("a word needs at least one letter or digit")
            seen.setdefault(key, word)
        if len(seen) > MAX_WORDS:
            raise ValueError(f"a list has more than {MAX_WORDS} words")
        return list(seen.values())
