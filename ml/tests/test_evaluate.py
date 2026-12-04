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
