"""Hand-written probe texts: known misses tracked across model versions (no target)."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PROBES_PATH = Path(__file__).with_name("probes.tsv")


@dataclass(frozen=True)
class Probe:
    language: str
    expected: str
    note: str
    text: str


def load_probes(path: Path = PROBES_PATH) -> list[Probe]:
    rows = [
        line.split("\t")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return [Probe(*(c.strip() for c in row)) for row in rows]


def probe_metrics(probes: list[Probe], predict: Callable[[list[str]], list[str]]) -> dict:
    preds = predict([p.text for p in probes])
    items = [
        {
            "language": p.language,
            "expected": p.expected,
            "predicted": q,
            "note": p.note,
            "text": p.text,
        }
        for p, q in zip(probes, preds, strict=True)
    ]
    return {
        "n": len(items),
        "correct": sum(i["expected"] == i["predicted"] for i in items),
        "items": items,
    }
