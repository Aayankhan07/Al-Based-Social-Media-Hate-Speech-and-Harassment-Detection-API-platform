import pytest

from moderation_ml.eval.adapters.base import CachedAdapter, CostModel, parse_cost
from moderation_ml.eval.adapters.ours import OursAdapter
from moderation_ml.schema import LABELS


def test_parse_cost():
    assert parse_cost("hourly:0.36") == CostModel("hourly", 0.36)
    assert parse_cost("per_1k:1.5") == CostModel("per_1k", 1.5)
    assert parse_cost("unknown") == CostModel("unknown", None)
    with pytest.raises(ValueError, match="hourly"):
        parse_cost("monthly:3")


def test_cost_per_1k():
    # 1,000 requests of 360 ms = 360 s of machine time; 3.6 USD/h = 0.001 USD/s -> 0.36 USD
    assert CostModel("hourly", 3.6).per_1k(360.0) == pytest.approx(0.36)
    assert CostModel("per_1k", 2.0).per_1k(None) == 2.0
    assert CostModel("hourly", 3.6).per_1k(None) is None
    assert CostModel("unknown").per_1k(100.0) is None
    assert "USD/h" in CostModel("hourly", 3.6).describe()
    assert CostModel("unknown").describe() == "unknown"


class Counting:
    name = "fake"

    def __init__(self, version="v1"):
        self.version = version
        self.calls = []

    def predict_texts(self, texts):
        self.calls.append(list(texts))
        return ["hate" if "x" in t else "neutral" for t in texts]


class Erroring(Counting):
    """Counts an error for every text containing 'bad'."""

    def __init__(self):
        super().__init__()
        self.errors = 0

    def predict_texts(self, texts):
        self.calls.append(list(texts))
        self.errors += sum("bad" in t for t in texts)
        return ["neutral" for _ in texts]


def test_cache_resumes_and_stores_no_text(tmp_path):
    path = tmp_path / "fake.jsonl"
    inner = Counting()
    assert CachedAdapter(inner, path).predict_texts(["ax", "b", "ax"]) == [
        "hate",
        "neutral",
        "hate",
    ]
    assert inner.calls == [["ax", "b"]]
    inner2 = Counting()
    assert CachedAdapter(inner2, path).predict_texts(["b", "c"]) == ["neutral", "neutral"]
    assert inner2.calls == [["c"]]
    assert '"ax"' not in path.read_text(encoding="utf-8")


def test_cache_ignores_lines_of_another_version(tmp_path):
    path = tmp_path / "fake.jsonl"
    CachedAdapter(Counting("v1"), path).predict_texts(["ax"])
    inner = Counting("v2")
    assert CachedAdapter(inner, path).predict_texts(["ax"]) == ["hate"]
    assert inner.calls == [["ax"]]
    inner3 = Counting("v2")
    CachedAdapter(inner3, path).predict_texts(["ax"])
    assert inner3.calls == []


def test_cache_skips_truncated_last_line(tmp_path):
    path = tmp_path / "fake.jsonl"
    CachedAdapter(Counting(), path).predict_texts(["ax"])
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"k": "abc", "lab')
    inner = Counting()
    assert CachedAdapter(inner, path).predict_texts(["ax", "b"]) == ["hate", "neutral"]
    assert inner.calls == [["b"]]
    inner3 = Counting()
    assert CachedAdapter(inner3, path).predict_texts(["ax", "b"]) == ["hate", "neutral"]
    assert inner3.calls == []


def test_cache_keeps_error_count_across_resume(tmp_path):
    path = tmp_path / "fake.jsonl"
    first = CachedAdapter(Erroring(), path)
    first.predict_texts(["bad one", "fine"])
    assert first.errors == 1
    inner = Erroring()
    second = CachedAdapter(inner, path)
    second.predict_texts(["bad one", "fine"])
    assert inner.calls == [] and second.errors == 1


def test_ours_adapter_wraps_the_baseline(tmp_path):
    from moderation_ml.train.baseline_tfidf import TfidfPredictor

    texts = ["you are vile scum", "lovely weather today", "go away idiot", "nice cat picture"]
    labels = ["hate", "neutral", "harassment", "neutral"]
    TfidfPredictor().fit(texts * 2, labels * 2).save(tmp_path)
    a = OursAdapter("baseline", "tfidf", tmp_path)
    assert a.name == "baseline" and a.version == "text-tfidf-baseline" and a.hub_id is None
    out = a.predict_texts(["you are vile scum", "nice cat picture"])
    assert len(out) == 2 and all(lbl in LABELS for lbl in out)
