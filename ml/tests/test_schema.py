import pytest
from pydantic import ValidationError

from moderation_ml.schema import Record, read_jsonl, write_jsonl


def test_record_roundtrip(tmp_path):
    r = Record(
        id="davidson:1",
        dataset="davidson",
        text="hi",
        language="en",
        label="neutral",
        target_groups=[],
        rationale_spans=[],
        split="train",
        source_label="2",
    )
    p = tmp_path / "x.jsonl"
    write_jsonl(p, [r])
    assert read_jsonl(p) == [r]


def test_record_rejects_bad_label():
    with pytest.raises(ValidationError):
        Record(id="x", dataset="d", text="t", language="en", label="spam", split="train")
