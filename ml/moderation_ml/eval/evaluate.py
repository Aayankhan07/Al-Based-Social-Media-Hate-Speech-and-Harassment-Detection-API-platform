import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Protocol

from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from moderation_ml.schema import LABELS, Record, read_jsonl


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


def load_predictor(kind: str, artifact: Path, model_file: str = "model.onnx") -> Predictor:
    if kind == "tfidf":
        from moderation_ml.train.baseline_tfidf import TfidfPredictor

        return TfidfPredictor.load(artifact)
    if kind == "onnx":
        from moderation_ml.export.onnx_predictor import OnnxPredictor

        return OnnxPredictor(artifact, model_file=model_file)
    raise ValueError(kind)


def _predict_all(pred: Predictor, recs: list[Record]) -> tuple[list[str], list[float]]:
    preds, lat = [], []
    for r in recs:
        t0 = time.perf_counter()
        preds.append(pred.predict_texts([r.text])[0])
        lat.append((time.perf_counter() - t0) * 1000)
    return preds, lat


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictor", choices=["tfidf", "onnx"], required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    recs = [r for f in sorted(a.data.glob("*.jsonl")) for r in read_jsonl(f) if r.split == a.split]
    preds, lat = _predict_all(load_predictor(a.predictor, a.artifact), recs)
    m = compute_metrics(recs, preds, lat)
    if a.predictor == "onnx" and (a.artifact / "model.fp32.onnx").exists():
        fp32_preds, _ = _predict_all(
            load_predictor("onnx", a.artifact, model_file="model.fp32.onnx"), recs
        )
        fp32_f1 = compute_metrics(recs, fp32_preds)["overall"]["macro_f1"]
        m["quantized"] = True
        m["fp32_macro_f1"] = fp32_f1
        if fp32_f1 - m["overall"]["macro_f1"] >= 0.01:
            m["quantization_regressed"] = True
            print(
                "WARNING: int8 macro-F1 dropped >= 1 point; serve TEXT_MODEL_FILE=model.fp32.onnx"
            )
    version_file = a.artifact / "version.txt"
    m["version"] = version_file.read_text().strip() if version_file.exists() else a.artifact.name
    out = a.out or a.artifact / "metrics.json"
    out.write_text(json.dumps(m, indent=2))
    summary = {k: round(v["macro_f1"], 4) for k, v in m["per_language"].items()}
    summary |= {f"dataset:{k}": round(v["macro_f1"], 4) for k, v in m["per_dataset"].items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
