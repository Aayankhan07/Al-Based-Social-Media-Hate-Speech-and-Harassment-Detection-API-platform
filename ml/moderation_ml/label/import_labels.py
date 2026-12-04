import argparse
import csv
from pathlib import Path

from moderation_ml.schema import Record, write_jsonl


def merge_annotations(
    rows_a: list[dict], rows_b: list[dict], adjudicated: list[dict]
) -> list[Record]:
    b = {r["id"]: r for r in rows_b}
    adj = {r["id"]: r for r in adjudicated}
    out = []
    for ra in rows_a:
        rb = b.get(ra["id"])
        if rb is None:
            continue
        if ra["label"] == rb["label"]:
            label, targets = ra["label"], ra["target_groups"]
        elif ra["id"] in adj:
            label, targets = adj[ra["id"]]["label"], adj[ra["id"]]["target_groups"]
        else:
            continue
        out.append(
            Record(
                id=ra["id"],
                dataset="own",
                text=ra["text"],
                language=ra["language"],
                label=label,
                target_groups=[t for t in targets.split("|") if t],
                uncertain=ra.get("uncertain", "0") == "1",
            )
        )
    return out


def _read(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--adjudicated", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/raw/own/own.jsonl"))
    a = p.parse_args(argv)
    adj = _read(a.adjudicated) if a.adjudicated else []
    recs = merge_annotations(_read(a.a), _read(a.b), adj)
    write_jsonl(a.out, recs)
    print(len(recs), "records ->", a.out)


if __name__ == "__main__":
    main()
