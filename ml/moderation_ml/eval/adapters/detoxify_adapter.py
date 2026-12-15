"""Detoxify `unbiased` (spec 12: unitary/unbiased-toxic-roberta). Install the `[bench]` extra."""

from collections.abc import Callable
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version

from moderation_ml.eval.adapters.mapping import detoxify_label

Scorer = Callable[[list[str]], dict[str, list[float]]]


class DetoxifyAdapter:
    name = "detoxify"
    hub_id = "unitary/unbiased-toxic-roberta"

    def __init__(self, scorer: Scorer | None = None, device: str = "cpu", batch_size: int = 32):
        self._scorer = scorer
        self.device = device
        self.batch_size = batch_size
        # Resolved here, not on load, so the cache and the run JSON carry the package version.
        try:
            self.version = f"detoxify-{package_version('detoxify')}-unbiased"
        except PackageNotFoundError:
            self.version = "detoxify-unbiased"

    def _load(self) -> Scorer:
        if self._scorer is None:
            from detoxify import Detoxify

            # DECISION: the detoxify package's "unbiased" checkpoint is the spec's model; the
            # owner confirms it matches unitary/unbiased-toxic-roberta before the run.
            self._scorer = Detoxify("unbiased", device=self.device).predict
        return self._scorer

    def predict_texts(self, texts: list[str]) -> list[str]:
        score = self._load()
        out: list[str] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            # detoxify squeezes its output: a one-text batch returns bare floats, not lists
            res = {k: v if isinstance(v, list) else [v] for k, v in score(chunk).items()}
            out += [
                detoxify_label({k: float(v[j]) for k, v in res.items()}) for j in range(len(chunk))
            ]
        return out
