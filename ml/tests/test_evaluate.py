from moderation_ml.eval.evaluate import compute_metrics
from moderation_ml.schema import Record


def _r(i, lang, label):
    return Record(id=f"d:{i}", dataset="d", text=f"t{i}", language=lang, label=label, split="test")


def test_compute_metrics_shape():
    recs = [
        _r(0, "en", "hate"),
        _r(1, "en", "neutral"),
        _r(2, "ur", "offensive"),
        _r(3, "ur-Latn", "harassment"),
    ]
    preds = ["hate", "neutral", "neutral", "harassment"]
    m = compute_metrics(recs, preds, latencies_ms=[10, 12, 9, 11])
    assert set(m) >= {"overall", "per_language", "per_dataset", "confusion", "latency_cpu_ms"}
    assert m["overall"]["accuracy"] == 0.75
    assert m["per_language"]["en"]["macro_f1"] == 1.0
    assert len(m["confusion"]) == 4 and sum(map(sum, m["confusion"])) == 4
    assert m["latency_cpu_ms"]["p95"] >= m["latency_cpu_ms"]["p50"]


class CountingPredictor:
    def __init__(self):
        self.calls = []

    def predict_texts(self, texts):
        self.calls.append(len(texts))
        return ["neutral" for _ in texts]


def test_predict_batched_and_latency_sample():
    from moderation_ml.eval.evaluate import measure_latency, predict_batched

    p = CountingPredictor()
    assert predict_batched(p, [f"t{i}" for i in range(10)], batch_size=4) == ["neutral"] * 10
    assert p.calls == [4, 4, 2]
    p.calls.clear()
    lat = measure_latency(p, [f"t{i}" for i in range(10)], n=3)
    assert len(lat) == 3 and p.calls == [1, 1, 1]
