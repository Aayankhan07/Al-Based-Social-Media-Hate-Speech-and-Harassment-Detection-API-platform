import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Protocol

from moderation_api.normalize import normalize
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from moderation_ml.eval.adversarial import robustness_metrics, sample_balanced
from moderation_ml.eval.bias import (
    bias_metrics,
    build_items,
    jigsaw_bias_metrics,
    load_jigsaw_bias,
)
from moderation_ml.eval.probes import load_probes, probe_metrics
from moderation_ml.schema import LABELS, Record, read_jsonl

SUITES = ("adversarial", "bias", "probes")


class Predictor(Protocol):
    def predict_texts(self, texts: list[str]) -> list[str]: ...


def _block(y, p) -> dict:
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=list(LABELS), zero_division=0)
    # DECISION: macro-F1 averages over labels present in this slice (sklearn's default), so a
    # language or dataset without e.g. harassment is not penalised for that absent class.
    present = [lbl for lbl in LABELS if lbl in set(y) | set(p)]
    return {
        "macro_f1": float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
        "accuracy": float(sum(a == b for a, b in zip(y, p, strict=True)) / len(y)),
        "per_class": {
            lbl: {"p": float(pr[i]), "r": float(rc[i]), "f1": float(f1[i])}
            for i, lbl in enumerate(LABELS)
        },
        "n": len(y),
    }


def compute_metrics(
    records: list[Record], preds: list[str], latencies_ms: list[float] | None = None
) -> dict:
    y = [r.label for r in records]
    out = {"overall": _block(y, preds), "per_language": {}, "per_dataset": {}}
    by_lang, by_ds = defaultdict(list), defaultdict(list)
    for r, p in zip(records, preds, strict=True):
        by_lang[r.language].append((r.label, p))
        by_ds[r.dataset].append((r.label, p))
    for k, pairs in by_lang.items():
        out["per_language"][k] = _block([a for a, _ in pairs], [b for _, b in pairs])
    for k, pairs in by_ds.items():
        out["per_dataset"][k] = _block([a for a, _ in pairs], [b for _, b in pairs])
    out["confusion"] = confusion_matrix(y, preds, labels=list(LABELS)).tolist()
    if latencies_ms:
        s = sorted(latencies_ms)
        out["latency_cpu_ms"] = {
            "p50": float(statistics.median(s)),
            "p95": float(s[min(len(s) - 1, int(0.95 * len(s)))]),
        }
    return out


class NormalizingPredictor:
    """Normalises every text first, exactly as the API does before inference (spec 05)."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def predict_texts(self, texts: list[str]) -> list[str]:
        return self.inner.predict_texts([normalize(t) for t in texts])

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        return self.inner.predict_proba([normalize(t) for t in texts])


def load_predictor(
    kind: str, artifact: Path, model_file: str = "model.onnx", normalize_inputs: bool = True
) -> Predictor:
    if kind == "tfidf":
        from moderation_ml.train.baseline_tfidf import TfidfPredictor

        pred = TfidfPredictor.load(artifact)
    elif kind == "onnx":
        from moderation_ml.export.onnx_predictor import OnnxPredictor

        pred = OnnxPredictor(artifact, model_file=model_file)
    else:
        raise ValueError(kind)
    return NormalizingPredictor(pred) if normalize_inputs else pred


def predict_batched(pred: Predictor, texts: list[str], batch_size: int = 64) -> list[str]:
    out: list[str] = []
    for i in range(0, len(texts), batch_size):
        out += pred.predict_texts(texts[i : i + batch_size])
    return out


def proba_batched(pred, texts: list[str], batch_size: int = 64) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for i in range(0, len(texts), batch_size):
        out += pred.predict_proba(texts[i : i + batch_size])
    return out


def run_suites(
    pred: Predictor,
    recs: list[Record],
    suites: tuple[str, ...] | list[str] = SUITES,
    *,
    batch_size: int = 64,
    adversarial_n: int = 500,
    jigsaw_bias: Path | None = None,
    jigsaw_bias_n: int = 50_000,
) -> dict:
    """Robustness, bias and probe suites (spec 08) as metrics.json blocks."""

    def predict(texts: list[str]) -> list[str]:
        return predict_batched(pred, texts, batch_size)

    out: dict = {}
    if "adversarial" in suites:
        out["robustness"] = robustness_metrics(sample_balanced(recs, adversarial_n), predict)
    if "bias" in suites:
        items = build_items()
        out["bias"] = bias_metrics(items, predict([i.text for i in items]))
        if jigsaw_bias is not None:
            df = load_jigsaw_bias(jigsaw_bias, jigsaw_bias_n)
            out["bias"]["jigsaw_bias"] = jigsaw_bias_metrics(
                df, lambda texts: proba_batched(pred, texts, batch_size)
            )
    if "probes" in suites:
        out["probes"] = probe_metrics(load_probes(), predict)
    return out


def measure_latency(pred: Predictor, texts: list[str], n: int = 500) -> list[float]:
    """Single-text latency (the API's case) on the first n texts."""
    lat = []
    for t in texts[:n]:
        t0 = time.perf_counter()
        pred.predict_texts([t])
        lat.append((time.perf_counter() - t0) * 1000)
    return lat


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictor", choices=["tfidf", "onnx"], required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--latency-sample", type=int, default=500)
    p.add_argument(
        "--suites",
        default=",".join(SUITES),
        help="comma-separated subset of adversarial,bias,probes; an empty string runs none",
    )
    p.add_argument(
        "--only-suites",
        action="store_true",
        help="skip the test-split metrics and latency; needs --out",
    )
    p.add_argument("--adversarial-n", type=int, default=500)
    p.add_argument(
        "--jigsaw-bias", type=Path, help="Kaggle jigsaw-unintended-bias train.csv (onnx only)"
    )
    p.add_argument("--jigsaw-bias-n", type=int, default=50_000)
    a = p.parse_args(argv)
    suites = [s for s in a.suites.split(",") if s]
    if set(suites) - set(SUITES):
        p.error(f"--suites must be a subset of {','.join(SUITES)}")
    if a.only_suites and a.out is None:
        p.error("--only-suites needs --out (it must not overwrite the artifact's metrics.json)")
    if a.jigsaw_bias and a.predictor != "onnx":
        p.error("--jigsaw-bias needs --predictor onnx (it scores with predict_proba)")
    recs = [r for f in sorted(a.data.glob("*.jsonl")) for r in read_jsonl(f) if r.split == a.split]
    texts = [r.text for r in recs]
    pred = load_predictor(a.predictor, a.artifact)
    m = {} if a.only_suites else _test_split_metrics(a, pred, recs, texts)
    m |= run_suites(
        pred,
        recs,
        suites,
        batch_size=a.batch_size,
        adversarial_n=a.adversarial_n,
        jigsaw_bias=a.jigsaw_bias,
        jigsaw_bias_n=a.jigsaw_bias_n,
    )
    version_file = a.artifact / "version.txt"
    m["version"] = version_file.read_text().strip() if version_file.exists() else a.artifact.name
    out = a.out or a.artifact / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(json.dumps(summarize(m), indent=2))


def summarize(m: dict) -> dict:
    summary = {k: round(v["macro_f1"], 4) for k, v in m.get("per_language", {}).items()}
    summary |= {
        f"dataset:{k}": round(v["macro_f1"], 4) for k, v in m.get("per_dataset", {}).items()
    }
    if "robustness" in m:
        r = m["robustness"]
        summary["adversarial_mean_drop"] = r["mean_drop_points"]
        summary[f"adversarial_max_drop ({r['max_drop_attack']})"] = r["max_drop_points"]
        summary["adversarial_passed"] = r["passed"]
    if "bias" in m:
        t = m["bias"]["templates"]
        summary["template_fpr"] = t["fpr_overall"]
        summary[f"template_max_group_fpr ({t['max_group']})"] = t["max_group_fpr"]
        summary["bias_passed"] = t["passed"]
    if "probes" in m:
        summary["probes_correct"] = f"{m['probes']['correct']}/{m['probes']['n']}"
    return summary


def _test_split_metrics(a, pred: Predictor, recs: list[Record], texts: list[str]) -> dict:
    preds = predict_batched(pred, texts, a.batch_size)
    m = compute_metrics(recs, preds, measure_latency(pred, texts, a.latency_sample))
    if a.predictor == "onnx" and (a.artifact / "model.fp32.onnx").exists():
        fp32 = load_predictor("onnx", a.artifact, model_file="model.fp32.onnx")
        fp32_preds = predict_batched(fp32, texts, a.batch_size)
        fp32_f1 = compute_metrics(recs, fp32_preds)["overall"]["macro_f1"]
        m["quantized"] = True
        m["fp32_macro_f1"] = fp32_f1
        if fp32_f1 - m["overall"]["macro_f1"] >= 0.01:
            m["quantization_regressed"] = True
            print(
                "WARNING: int8 macro-F1 dropped >= 1 point; serve TEXT_MODEL_FILE=model.fp32.onnx"
            )
    return m


if __name__ == "__main__":
    main()
