from moderation_ml.data.split import dedupe_and_split
from moderation_ml.schema import Record


def _r(i, text, label="neutral", split="unsplit"):
    return Record(id=f"d:{i}", dataset="d", text=text, language="en", label=label, split=split)


def test_dedupe_keeps_first_and_splits_stratified():
    recs = [_r(i, f"text {i % 50}", label="hate" if i % 2 else "neutral") for i in range(200)]
    out = dedupe_and_split(recs)
    assert len(out) == 50  # 150 duplicates dropped
    splits = {s: sum(1 for r in out if r.split == s) for s in ("train", "dev", "test")}
    assert splits["train"] >= 35 and splits["dev"] >= 4 and splits["test"] >= 4


def test_source_split_preserved():
    recs = [_r(1, "a", split="test"), _r(2, "b", split="train")]
    assert {r.split for r in dedupe_and_split(recs)} == {"test", "train"}
