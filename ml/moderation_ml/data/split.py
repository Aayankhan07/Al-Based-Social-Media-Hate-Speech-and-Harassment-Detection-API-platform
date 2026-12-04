import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path

from moderation_ml.data.unify import UNIFIERS
from moderation_ml.normalize import dedupe_key
from moderation_ml.schema import Record, write_jsonl

SEED = 20261205


def dedupe_and_split(
    records: list[Record], seed: int = SEED, ratios=(0.8, 0.1, 0.1)
) -> list[Record]:
    seen: set[str] = set()
    kept: list[Record] = []
    for r in records:
        k = dedupe_key(r.text)
        if k in seen:
            continue
        seen.add(k)
        kept.append(r)
    rng = random.Random(seed)
    by_label: dict[str, list[Record]] = defaultdict(list)
    for r in kept:
        if r.split == "unsplit":
            by_label[r.label].append(r)
    for recs in by_label.values():
        rng.shuffle(recs)
        n = len(recs)
        n_train = int(n * ratios[0])
        n_dev = int(n * ratios[1])
        for i, r in enumerate(recs):
            r.split = "train" if i < n_train else "dev" if i < n_train + n_dev else "test"
    return kept


def write_manifest(path: Path, records: list[Record]) -> str:
    h = hashlib.sha256()
    for r in sorted(records, key=lambda r: r.id):
        h.update(f"{r.id}\t{r.label}\t{r.split}\n".encode())
    digest = h.hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{digest}  n={len(records)}\n")
    return digest


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--manifests", type=Path, default=Path("ml/data/manifests"))
    p.add_argument("datasets", nargs="*", default=list(UNIFIERS))
    a = p.parse_args(argv)
    for name in a.datasets:
        raw = a.raw / name
        if not raw.exists():
            print(f"skip {name}: {raw} missing")
            continue
        recs = dedupe_and_split(UNIFIERS[name](raw))
        write_jsonl(a.out / f"{name}.jsonl", recs)
        print(name, len(recs), write_manifest(a.manifests / f"{name}.sha256", recs))


if __name__ == "__main__":
    main()
