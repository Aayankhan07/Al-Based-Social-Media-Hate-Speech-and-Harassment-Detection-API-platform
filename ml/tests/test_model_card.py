import json

from moderation_ml.eval.adapters.mapping import MAPPING_DOC
from moderation_ml.eval.benchmark_external import CAVEAT
from moderation_ml.eval.model_card import SECTIONS, main, render_model_card

# Fixture values for rendering only; not results.
METRICS = {
    "version": "text-xlmr-2026.12.10-abcd",
    "quantized": True,
    "overall": {"macro_f1": 0.7, "accuracy": 0.8, "n": 10},
    "per_language": {
        "en": {"macro_f1": 0.75, "accuracy": 0.8, "n": 4},
        "ur": {"macro_f1": 0.6, "accuracy": 0.7, "n": 3},
    },
    "per_dataset": {"own": {"macro_f1": 0.65, "accuracy": 0.7, "n": 5}},
    "confusion": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    "latency_cpu_ms": {"p50": 12.0, "p95": 30.0},
    "robustness": {
        "n_items": 5,
        "attacks": {
            "leet": {"n": 5, "acc_original": 0.8, "acc_perturbed": 0.6, "drop_points": 20.0},
            "homoglyph": {"n": 0},
        },
        "mean_drop_points": 20.0,
        "max_drop_points": 20.0,
        "max_drop_attack": "leet",
        "passed": False,
    },
    "bias": {
        "templates": {
            "n": 10,
            "fpr_overall": 0.1,
            "per_group": {"religion": {"n": 5, "fpr": 0.2}},
            "max_group_fpr": 0.2,
            "max_group": "religion",
            "passed": False,
        }
    },
}


def test_sections_and_values():
    md = render_model_card(METRICS, manifests={"own": {"sha256": "a" * 64, "n": 12}})
    for h in SECTIONS:
        assert f"\n{h}\n" in md
    assert [md.index(h) for h in SECTIONS] == sorted(md.index(h) for h in SECTIONS)
    assert "# Model card: text-xlmr-2026.12.10-abcd" in md
    assert "| overall | 0.700 | 0.800 | 10 |" in md
    assert "| en | 0.750 | 0.800 | 4 |" in md
    assert "| own | `aaaaaaaaaaaaaaaa…` | 12 |" in md
    assert "| leet | 5 | 0.800 | 0.600 | 20.00 |" in md and "| homoglyph |" not in md
    assert "| religion | 5 | 20.0% |" in md
    assert "p50 12.0 ms, p95 30.0 ms" in md
    assert "Cohen's κ per label): pending" in md
    assert "Pending: run `benchmark_external.py`" in md


def test_benchmark_and_kappa():
    bench = {"systems": {}, "missing": [], "caveat": CAVEAT, "mapping": MAPPING_DOC}
    md = render_model_card(METRICS, benchmark=bench, kappa={"hate": 0.81})
    assert "| llama_guard_3 | pending |" in md and "Caveat:" in md
    assert "| hate | 0.810 |" in md


def test_minimal_metrics_are_pending():
    md = render_model_card({"version": "v"})
    assert md.count("Pending") >= 5


def test_cli_writes_the_card(tmp_path):
    m = tmp_path / "metrics.json"
    m.write_text(json.dumps(METRICS), encoding="utf-8")
    out = tmp_path / "card.md"
    main(
        [
            "--metrics",
            str(m),
            "--manifests",
            str(tmp_path),
            "--kappa",
            "hate=0.81",
            "--out",
            str(out),
        ]
    )
    text = out.read_text(encoding="utf-8")
    assert "metrics.json sha256" in text and "| hate | 0.810 |" in text


def test_subset_is_stated():
    run = {
        "version": "v",
        "macro_f1": {},
        "identity_fpr": None,
        "adversarial_mean_drop": None,
        "latency_ms": {"median": 1.0},
        "hardware": "cpu",
        "n_items": 50,
        "n_items_total": 500,
        "subset": "stratified by dataset, seed 42",
    }
    bench = {"systems": {"ours": run}, "missing": [], "caveat": CAVEAT, "mapping": MAPPING_DOC}
    md = render_model_card(METRICS, benchmark=bench)
    assert "benchmark used a subset" in md and "ours: 50 of 500 items" in md
    assert "benchmark used a subset" not in render_model_card(METRICS)
