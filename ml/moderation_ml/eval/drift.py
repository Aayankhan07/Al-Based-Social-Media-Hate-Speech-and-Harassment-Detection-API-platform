"""Weekly drift monitor (spec 11).

  sample   draw up to N recent text requests with stored input, served by the active text
           version, into data/drift/<date>/: to_label.csv (for annotators, no model label),
           predictions.jsonl (model labels, kept apart) and meta.json
  record   read the labelled CSV, compute macro-F1 of the served labels against the gold
           labels, upsert one metrics_history row
  history  print the drift series as a markdown table

Raw text only ever lands in data/ (git-ignored). Needs DATABASE_URL. Weekly, manual trigger.
"""

import argparse
import csv
import json
import os
import random
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from moderation_api.db.models import MetricsHistory, ModelVersion, RequestRecord
from moderation_api.detectors.base import LABELS
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import Session

from moderation_ml.eval.evaluate import _block

METRIC = "drift_macro_f1"
SKIP = "skip"


@dataclass
class DriftItem:
    request_id: str
    language: str
    text: str
    model_label: str


def active_version(db: Session, detector: str) -> str | None:
    return db.scalar(
        select(ModelVersion.version).where(
            ModelVersion.detector == detector, ModelVersion.status == "active"
        )
    )


def sample_requests(
    db: Session,
    *,
    now: datetime,
    n: int = 100,
    days: int = 7,
    detector: str = "text",
    model_version: str | None = None,
    sample_date: date | None = None,
) -> tuple[str, list[DriftItem]]:
    version = model_version or active_version(db, detector)
    if version is None:
        raise LookupError(f"no active {detector} version; pass --model-version")
    # DECISION: text only; image inputs are never stored, so they cannot be relabelled.
    rows = db.execute(
        select(
            RequestRecord.id,
            RequestRecord.language_detected,
            RequestRecord.input_text,
            RequestRecord.label,
        )
        .where(
            RequestRecord.endpoint == detector,
            RequestRecord.model_version == version,
            RequestRecord.input_text.is_not(None),
            RequestRecord.created_at >= now - timedelta(days=days),
        )
        .order_by(RequestRecord.id)
    ).all()
    # DECISION: seeded by the sample date (--date when given), not the wall clock (ruling 15b).
    rng = random.Random(int((sample_date or now.date()).strftime("%Y%m%d")))
    picked = sorted(rng.sample(list(rows), min(n, len(rows))), key=lambda r: r[0])
    return version, [DriftItem(rid, lang, text, label) for rid, lang, text, label in picked]


def _cell(value: str) -> str:
    """Neutralise spreadsheet formulas: the sample holds raw user text and is opened in Excel."""
    return "'" + value if value.startswith(("=", "+", "-", "@", "\t", "\r")) else value


def write_sample(
    out_dir: Path, *, version: str, detector: str, sample_date: date, items: list[DriftItem]
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "to_label.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["request_id", "language", "text", "gold_label"])
        for it in items:
            w.writerow([it.request_id, _cell(it.language), _cell(it.text), ""])
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            row = {
                "request_id": it.request_id,
                "language": it.language,
                "model_label": it.model_label,
            }
            f.write(json.dumps(row) + "\n")
    meta = {
        "detector": detector,
        "model_version": version,
        "sample_date": sample_date.isoformat(),
        "n": len(items),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_labelled(out_dir: Path) -> tuple[dict, list[tuple[str, str, str]]]:
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    lines = (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    preds = {r["request_id"]: r for r in map(json.loads, filter(None, lines))}
    pairs: list[tuple[str, str, str]] = []
    problems: list[str] = []
    with open(out_dir / "to_label.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gold = (row.get("gold_label") or "").strip()
            if gold == SKIP:
                continue
            p = preds.get(row["request_id"])
            if gold not in LABELS or p is None:
                # Never echo the cell: it is annotator input, the row may sit next to raw text.
                problems.append(f"{row.get('request_id', '?')}: missing or invalid gold_label")
                continue
            pairs.append((gold, p["model_label"], p["language"]))
    if problems:
        raise ValueError("rows without a valid gold_label:\n" + "\n".join(problems[:20]))
    if not pairs:
        raise ValueError("no labelled rows (every gold_label is skip)")
    return meta, pairs


def score_pairs(pairs: list[tuple[str, str, str]]) -> dict:
    # Same macro-F1 definition as the offline metrics (labels present in gold or predictions).
    out = _block([g for g, _, _ in pairs], [p for _, p, _ in pairs])
    langs = sorted({lang for _, _, lang in pairs})
    out["per_language"] = {
        lang: _block([g for g, _, x in pairs if x == lang], [p for _, p, x in pairs if x == lang])[
            "macro_f1"
        ]
        for lang in langs
    }
    return out


def record_score(db: Session, *, meta: dict, scores: dict) -> MetricsHistory:
    day = date.fromisoformat(meta["sample_date"])
    db.execute(
        delete(MetricsHistory).where(
            MetricsHistory.detector == meta["detector"],
            MetricsHistory.metric == METRIC,
            MetricsHistory.model_version == meta["model_version"],
            MetricsHistory.sample_date == day,
        )
    )
    row = MetricsHistory(
        id=f"mh_{uuid.uuid4().hex}",
        detector=meta["detector"],
        model_version=meta["model_version"],
        metric=METRIC,
        value=scores["macro_f1"],
        n=scores["n"],
        sample_date=day,
        detail={k: v for k, v in scores.items() if k not in ("macro_f1", "n")},
    )
    db.add(row)
    db.commit()
    return row


def history_table(db: Session, detector: str = "text") -> str:
    rows = db.scalars(
        select(MetricsHistory)
        .where(MetricsHistory.detector == detector, MetricsHistory.metric == METRIC)
        .order_by(MetricsHistory.sample_date)
    ).all()
    out = [
        f"{METRIC} ({detector}), {len(rows)} samples",
        "",
        "| sample_date | model_version | n | macro_f1 |",
        "| --- | --- | --- | --- |",
    ]
    out += [f"| {r.sample_date} | {r.model_version} | {r.n} | {r.value:.4f} |" for r in rows]
    return "\n".join(out)


def _engine():
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("set DATABASE_URL")
    for plain in ("postgresql://", "postgres://"):
        if url.startswith(plain):  # only psycopg 3 is installed
            url = "postgresql+psycopg://" + url[len(plain) :]
    return create_engine(url, hide_parameters=True)  # errors must not quote raw text


def main(argv=None, *, engine=None, now: datetime | None = None) -> None:
    p = argparse.ArgumentParser(description="weekly drift monitor (spec 11)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out-root", type=Path, default=Path("data/drift"))
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--days", type=int, default=7)
    s.add_argument("--detector", default="text")
    s.add_argument("--model-version", default=None)
    s.add_argument("--date", default=None, help="sample date (default today, UTC)")
    s.add_argument("--force", action="store_true", help="overwrite an existing to_label.csv")
    r = sub.add_parser("record")
    r.add_argument("--dir", type=Path, required=True)
    h = sub.add_parser("history")
    h.add_argument("--detector", default="text")
    a = p.parse_args(argv)
    engine = engine or _engine()
    now = now or datetime.now(UTC)
    with Session(engine) as db:
        if a.cmd == "sample":
            day = date.fromisoformat(a.date) if a.date else now.date()
            out = a.out_root / day.isoformat()
            if (out / "to_label.csv").exists() and not a.force:
                # The file may hold an annotator's work (ruling 15a).
                raise SystemExit(f"{out / 'to_label.csv'} exists; pass --force to overwrite")
            version, items = sample_requests(
                db,
                now=now,
                n=a.n,
                days=a.days,
                detector=a.detector,
                model_version=a.model_version,
                sample_date=day,
            )
            if not items:
                raise SystemExit(
                    f"no text requests from {version} in the last {a.days} days; nothing written"
                )
            write_sample(out, version=version, detector=a.detector, sample_date=day, items=items)
            print(f"{len(items)} requests from {version} -> {out}/to_label.csv")
            print("Fill gold_label (hate|offensive|harassment|neutral|skip) without looking up")
            print("the model's label, then run: drift record --dir", out)
        elif a.cmd == "record":
            meta, pairs = read_labelled(a.dir)
            row = record_score(db, meta=meta, scores=score_pairs(pairs))
            print(f"{METRIC} {row.sample_date} {row.model_version}: {row.value:.4f} (n={row.n})")
        else:
            print(history_table(db, a.detector))


if __name__ == "__main__":
    main()
