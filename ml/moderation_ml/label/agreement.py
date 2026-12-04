import argparse
import csv
from collections import Counter
from pathlib import Path

from moderation_ml.schema import LABELS


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def per_label_kappa(a: list[str], b: list[str], labels: list[str]) -> dict[str, float]:
    return {lbl: cohen_kappa([x == lbl for x in a], [y == lbl for y in b]) for lbl in labels}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Cohen's kappa between two labelled CSVs")
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    x = p.parse_args(argv)
    with open(x.a, encoding="utf-8") as f:
        ra = {r["id"]: r["label"] for r in csv.DictReader(f) if r["label"]}
    with open(x.b, encoding="utf-8") as f:
        rb = {r["id"]: r["label"] for r in csv.DictReader(f) if r["label"]}
    ids = sorted(set(ra) & set(rb))
    a, b = [ra[i] for i in ids], [rb[i] for i in ids]
    print(f"n={len(ids)} overall kappa={cohen_kappa(a, b):.3f}")
    for lbl, k in per_label_kappa(a, b, list(LABELS)).items():
        print(f"  {lbl:<11} kappa={k:.3f}{'' if k >= 0.70 else '  < 0.70'}")


if __name__ == "__main__":
    main()
