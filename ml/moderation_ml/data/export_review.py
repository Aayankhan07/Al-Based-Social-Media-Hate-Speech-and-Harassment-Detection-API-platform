"""Export human-reviewed items as training records (spec 09, Retraining loop).

Reads review_items joined with requests from DATABASE_URL and writes the items not exported
before to data/processed/review_<date>.jsonl (git-ignored) plus a committed manifest. Only text
requests from keys with store_inputs=true, in en/ur/ur-Latn, are exported.
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine, text

from moderation_ml.data.split import write_manifest
from moderation_ml.normalize import dedupe_key
from moderation_ml.schema import LANGS, Record, read_jsonl, write_jsonl

OVERTURN_WEIGHT = 2.0
RETRAIN_MIN = 300  # spec 09: retrain when >= 300 new reviewed items exist

QUERY = """
SELECT r.id AS request_id, r.input_text, r.language_detected, ri.status, ri.final_label,
       ri.final_target_groups
FROM review_items ri
JOIN requests r ON r.id = ri.request_id
JOIN api_keys k ON k.id = r.api_key_id
WHERE ri.status IN ('agreed', 'overturned')
  AND r.endpoint = 'text'
  AND r.input_text IS NOT NULL
  AND k.store_inputs = :yes
ORDER BY ri.reviewed_at, r.id
"""


def record_weight(r: Record) -> float:
    """Training weight: overturned review items count double (spec 09)."""
    return OVERTURN_WEIGHT if r.dataset == "review" and r.source_label == "overturned" else 1.0


def heldout_keys(processed: Path) -> set[str]:
    """Dedupe keys of every dev/test record, so reviewed texts never leak into evaluation."""
    keys: set[str] = set()
    for f in sorted(processed.glob("*.jsonl")):
        if f.name.startswith("review_"):
            continue
        keys |= {dedupe_key(r.text) for r in read_jsonl(f) if r.split in ("dev", "test")}
    return keys


def rows_to_records(
    rows: list[dict], exclude_keys: set[str]
) -> tuple[list[Record], dict[str, int]]:
    out: list[Record] = []
    skipped = {"language": 0, "empty": 0, "overlap": 0, "duplicate": 0}
    seen: set[str] = set()
    for row in rows:
        if row["language_detected"] not in LANGS:
            skipped["language"] += 1
            continue
        body = (row["input_text"] or "").strip()
        if not body:
            skipped["empty"] += 1
            continue
        key = dedupe_key(body)
        if key in exclude_keys:
            skipped["overlap"] += 1
            continue
        if key in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(key)
        targets = row["final_target_groups"]
        if isinstance(targets, str):  # SQLite returns JSON as text; Postgres returns a list
            targets = json.loads(targets)
        out.append(
            Record(
                id=f"review:{row['request_id']}",
                dataset="review",
                text=body,
                language=row["language_detected"],
                label=row["final_label"],
                target_groups=list(targets or []),
                # DECISION: reviewed items only ever train; dev/test stay the fixed benchmark.
                split="train",
                source_label=row["status"],
            )
        )
    return out, skipped


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--manifests", type=Path, default=Path("ml/data/manifests"))
    p.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    a = p.parse_args(argv)
    target = a.out / f"review_{a.date}.jsonl"
    if target.exists():
        sys.exit(f"{target} already exists; one export per day")
    previous = [r for f in sorted(a.out.glob("review_*.jsonl")) for r in read_jsonl(f)]
    done = {r.id for r in previous}
    exclude = heldout_keys(a.out) | {dedupe_key(r.text) for r in previous}
    eng = create_engine(os.environ["DATABASE_URL"], hide_parameters=True)
    with eng.connect() as c:
        rows = [dict(m) for m in c.execute(text(QUERY), {"yes": True}).mappings()]
    # DECISION: incremental — items already exported are skipped, so the purge of old inputs
    # never shrinks the training data and no item is counted twice.
    rows = [r for r in rows if f"review:{r['request_id']}" not in done]
    recs, skipped = rows_to_records(rows, exclude)
    overturned = sum(r.source_label == "overturned" for r in recs)
    print(json.dumps({"new": len(recs), "overturned": overturned, "skipped": skipped}))
    if not recs:
        print("nothing new to export")
        return
    if len(recs) < RETRAIN_MIN:
        print(
            f"note: spec 09 retrains at >= {RETRAIN_MIN} new reviewed items; "
            f"this export has {len(recs)}"
        )
    write_jsonl(target, recs)
    digest = write_manifest(a.manifests / f"review_{a.date}.sha256", recs)
    print("wrote", target, digest)


if __name__ == "__main__":
    main()
