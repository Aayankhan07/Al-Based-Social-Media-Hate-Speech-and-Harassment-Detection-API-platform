"""Adapter protocol, cost basis and the resumable prediction cache."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol


class Adapter(Protocol):
    """Turns texts into our labels. Optional attributes: version, hub_id, errors."""

    name: str

    def predict_texts(self, texts: list[str]) -> list[str]: ...


@dataclass(frozen=True)
class CostModel:
    """Price basis for cost per 1,000 requests; the owner supplies the published rate."""

    kind: Literal["hourly", "per_1k", "unknown"]
    usd: float | None = None

    def per_1k(self, median_latency_ms: float | None) -> float | None:
        if self.kind == "per_1k":
            return self.usd
        if self.kind == "hourly" and self.usd is not None and median_latency_ms is not None:
            # 1,000 sequential requests use 1000 * latency_ms / 1000 = latency_ms seconds.
            return round(median_latency_ms * self.usd / 3600, 6)
        return None

    def describe(self) -> str:
        if self.kind == "hourly":
            return f"{self.usd} USD/h x median single-request latency"
        if self.kind == "per_1k":
            return f"{self.usd} USD per 1,000 requests (API price)"
        return "unknown"


def parse_cost(spec: str) -> CostModel:
    if spec == "unknown":
        return CostModel("unknown")
    kind, _, value = spec.partition(":")
    if kind not in ("hourly", "per_1k") or not value:
        raise ValueError(f"cost must be hourly:<usd>, per_1k:<usd> or unknown, got {spec!r}")
    return CostModel(kind, float(value))  # type: ignore[arg-type]


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedAdapter:
    """Labels remembered by text hash in a JSONL file, so an interrupted GPU run resumes.

    Only hashes, labels, the adapter version and an error flag are written, never text.
    Lines written under another adapter version are ignored; a truncated last line is skipped.
    """

    def __init__(self, inner: Adapter, path: Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.version = getattr(inner, "version", None)
        self.hub_id = getattr(inner, "hub_id", None)
        self.path = path
        self.errors = 0
        self._labels: dict[str, str] = {}
        self._flagged: set[str] = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    key, label, version = row["k"], row["label"], row.get("v")
                except (ValueError, KeyError, TypeError):
                    continue  # blank or truncated line from a killed run
                if version != self.version:
                    continue
                self._labels[key] = label
                if row.get("err"):
                    self._flagged.add(key)

    def predict_texts(self, texts: list[str]) -> list[str]:
        todo = [t for t in dict.fromkeys(texts) if text_key(t) not in self._labels]
        if todo:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # DECISION: an adapter that counts errors is called one text at a time so each
            # cached line can carry its own error flag; others are called once per batch.
            chunks = [[t] for t in todo] if hasattr(self.inner, "errors") else [todo]
            with open(self.path, "a", encoding="utf-8") as f:
                if f.tell() and not self._ends_with_newline():
                    f.write("\n")  # a killed run left a fragment; do not glue a record to it
                for chunk in chunks:
                    before = getattr(self.inner, "errors", 0)
                    labels = self.inner.predict_texts(chunk)
                    failed = getattr(self.inner, "errors", 0) > before
                    for t, lbl in zip(chunk, labels, strict=True):
                        key = text_key(t)
                        self._labels[key] = lbl
                        if failed:
                            self._flagged.add(key)
                        row = {"k": key, "label": lbl, "v": self.version}
                        if failed:
                            row["err"] = True
                        f.write(json.dumps(row) + "\n")
                    f.flush()
        self.errors += sum(text_key(t) in self._flagged for t in texts)
        return [self._labels[text_key(t)] for t in texts]

    def _ends_with_newline(self) -> bool:
        with open(self.path, "rb") as f:
            f.seek(-1, 2)
            return f.read(1) == b"\n"
