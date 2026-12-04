from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Label = Literal["hate", "offensive", "harassment", "neutral"]
Lang = Literal["en", "ur", "ur-Latn"]
LABELS: tuple[str, ...] = ("hate", "offensive", "harassment", "neutral")
LANGS: tuple[str, ...] = ("en", "ur", "ur-Latn")
TARGET_GROUPS: tuple[str, ...] = (
    "religion",
    "ethnicity",
    "nationality",
    "gender",
    "sexual_orientation",
    "disability",
    "caste",
    "political",
    "other",
)


class Record(BaseModel):
    id: str
    dataset: str
    text: str = Field(min_length=1)
    language: Lang
    label: Label
    target_groups: list[str] = []
    rationale_spans: list[list[int]] = []
    split: Literal["train", "dev", "test", "unsplit"] = "unsplit"
    source_label: str = ""
    uncertain: bool = False


def read_jsonl(path: Path) -> list[Record]:
    with open(path, encoding="utf-8") as f:
        return [Record.model_validate_json(line) for line in f if line.strip()]


def write_jsonl(path: Path, records: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
