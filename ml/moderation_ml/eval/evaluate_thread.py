"""Thread detector evaluation (docs/spec/06-thread-detector.md, Evaluation).

Session-level precision/recall/F1 of harassment_score >= 0.5, pattern confusion, offender and
target attribution, latency per 50-message thread, and a failure reason for every
misclassified session. Runs the API's own ThreadV1Detector over a text detector.
"""

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from moderation_api.detectors.base import DetectorInput, ThreadMessage
from moderation_api.detectors.thread import ThreadV1Detector
from moderation_api.langid import detect_language
from pydantic import BaseModel
from sklearn.metrics import precision_recall_fscore_support

from moderation_ml.data.synth_threads import POSITIVE, Session, read_sessions

THRESHOLD = 0.5


class SessionPrediction(BaseModel):
    id: str
    score: float
    pattern: str
    offenders: list[str]
    targets: list[str]
    flagged_ids: list[str]  # messages the text detector labelled non-neutral


def build_detector(kind: str, artifact: Path | None = None, model_file: str = "model.onnx"):
    if kind == "stub":
        from moderation_api.detectors.stub import StubTextDetector

        text = StubTextDetector()
    else:
        from moderation_api.detectors.text_onnx import OnnxTextDetector

        # Deferred, like the API: thread messages never get occlusion spans.
        text = OnnxTextDetector(str(artifact), model_file=model_file, defer_explanations=True)
    text.load()
    det = ThreadV1Detector(text, detect_language)
    det.load()
    return det


def _thread_messages(s: Session) -> list[ThreadMessage]:
    return [
        ThreadMessage(
            id=m.id, author_id=m.author_id, text=m.text, reply_to=m.reply_to, timestamp=m.timestamp
        )
        for m in s.messages
    ]


def predict_session(detector, s: Session) -> SessionPrediction:
    out = detector.predict(DetectorInput(messages=_thread_messages(s)))
    res = out.extra["thread"]
    return SessionPrediction(
        id=s.id,
        score=res.harassment_score,
        pattern=res.pattern,
        offenders=[a.author_id for a in res.offenders],
        targets=[a.author_id for a in res.targets],
        flagged_ids=[p.id for p in out.extra["messages"] if p.output.label != "neutral"],
    )


def failure_reason(s: Session, p: SessionPrediction, threshold: float = THRESHOLD) -> str | None:
    predicted = p.score >= threshold
    if predicted == bool(s.label):
        return None
    attacks = {m.id for m in s.messages if m.source_label != "neutral"}
    flagged = set(p.flagged_ids)
    if not predicted:  # missed harassment session
        if len(attacks & flagged) < 3:
            return "text_model_missed_attacks"
        if s.target not in p.targets:
            return "target_misresolved"
        if p.pattern not in POSITIVE:
            return "pattern_rule_not_met"
        return "below_threshold"
    if s.pattern == "single_incident":
        return "single_strong_message"
    if flagged - attacks:
        return "neutral_messages_flagged"
    return "other_false_positive"


def _prf(pairs, threshold: float) -> dict:
    if not pairs:
        return {"n": 0}
    y = [s.label for s, _ in pairs]
    yhat = [int(p.score >= threshold) for _, p in pairs]
    pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    return {
        "n": len(y),
        "positives": int(sum(y)),
        "precision": float(pr),
        "recall": float(rc),
        "f1": float(f1),
    }


def _grouped(pairs, key) -> dict[str, list]:
    out: dict[str, list] = defaultdict(list)
    for s, p in pairs:
        out[key(s)].append((s, p))
    return dict(sorted(out.items()))


def compute_thread_metrics(
    sessions: list[Session], preds: list[SessionPrediction], threshold: float = THRESHOLD
) -> dict:
    by_id = {p.id: p for p in preds}
    pairs = [(s, by_id[s.id]) for s in sessions]
    confusion: dict[str, Counter] = defaultdict(Counter)
    for s, p in pairs:
        confusion[s.pattern][p.pattern] += 1
    positives = [(s, p) for s, p in pairs if s.label == 1]
    attributed = [(s, p) for s, p in positives if p.offenders]
    targeted = [(s, p) for s, p in pairs if s.target and p.targets]
    failures = Counter(r for s, p in pairs if (r := failure_reason(s, p, threshold)))
    return {
        "threshold": threshold,
        "overall": _prf(pairs, threshold),
        "per_language": {
            k: _prf(v, threshold) for k, v in _grouped(pairs, lambda s: s.language).items()
        },
        "per_structure": {
            k: _prf(v, threshold) for k, v in _grouped(pairs, lambda s: s.structure).items()
        },
        "per_pattern": {
            k: {"n": len(v), "flagged_rate": sum(p.score >= threshold for _, p in v) / len(v)}
            for k, v in _grouped(pairs, lambda s: s.pattern).items()
        },
        "pattern_confusion": {k: dict(v) for k, v in sorted(confusion.items())},
        "offender_precision_at_1": (
            sum(p.offenders[0] in s.offenders for s, p in attributed) / len(attributed)
            if attributed
            else None
        ),
        "offender_coverage": len(attributed) / len(positives) if positives else None,
        "target_accuracy": (
            sum(p.targets[0] == s.target for s, p in targeted) / len(targeted) if targeted else None
        ),
        "failures": dict(failures),
    }


def latency_threads(
    sessions: list[Session], size: int = 50, n: int = 30
) -> list[list[ThreadMessage]]:
    """n threads of exactly `size` messages cut from the sessions' messages (ids t0..)."""
    pool = [m for s in sessions for m in s.messages]
    threads = []
    for k in range(n):
        start = (k * size) % max(len(pool) - size, 1)
        chunk = pool[start : start + size]
        if len(chunk) < size:
            break
        threads.append(
            [
                ThreadMessage(id=f"t{i}", author_id=m.author_id, text=m.text)
                for i, m in enumerate(chunk)
            ]
        )
    return threads


def measure_latency(detector, threads: list[list[ThreadMessage]]) -> dict:
    if not threads:
        return {"n": 0}
    detector.predict(DetectorInput(messages=threads[0]))  # warm-up
    ms = []
    for t in threads:
        t0 = time.perf_counter()
        detector.predict(DetectorInput(messages=t))
        ms.append((time.perf_counter() - t0) * 1000)
    q = statistics.quantiles(ms, n=100, method="inclusive") if len(ms) > 1 else [ms[0]] * 99
    return {"n": len(ms), "p50": round(q[49], 1), "p95": round(q[94], 1)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Evaluate the thread detector on labelled sessions")
    p.add_argument("--sessions", type=Path, default=Path("data/processed/threads/synthetic.jsonl"))
    p.add_argument("--text", choices=["stub", "onnx"], default="onnx")
    p.add_argument("--artifact", type=Path, default=Path("data/artifacts/text"))
    p.add_argument("--model-file", default="model.onnx")
    p.add_argument("--out", type=Path, default=Path("data/eval/thread/metrics.json"))
    p.add_argument("--failures", type=Path, default=Path("data/eval/thread/failures.jsonl"))
    p.add_argument("--latency-threads", type=int, default=30)
    a = p.parse_args(argv)
    sessions = read_sessions(a.sessions)
    det = build_detector(a.text, a.artifact, a.model_file)
    preds = [predict_session(det, s) for s in sessions]
    metrics = compute_thread_metrics(sessions, preds)
    metrics["model_version"] = det.version
    metrics["sessions_file"] = str(a.sessions)
    metrics["latency_50"] = measure_latency(det, latency_threads(sessions, 50, a.latency_threads))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(metrics, indent=2))
    a.failures.parent.mkdir(parents=True, exist_ok=True)
    by_id = {q.id: q for q in preds}
    with open(a.failures, "w", encoding="utf-8") as f:  # ids and numbers only, no text
        for s in sessions:
            q = by_id[s.id]
            reason = failure_reason(s, q)
            if reason:
                row = {
                    "id": s.id,
                    "language": s.language,
                    "pattern": s.pattern,
                    "structure": s.structure,
                    "label": s.label,
                    "score": q.score,
                    "predicted_pattern": q.pattern,
                    "reason": reason,
                }
                f.write(json.dumps(row) + "\n")
    keys = ("model_version", "overall", "offender_precision_at_1", "latency_50", "failures")
    print(json.dumps({k: metrics[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
