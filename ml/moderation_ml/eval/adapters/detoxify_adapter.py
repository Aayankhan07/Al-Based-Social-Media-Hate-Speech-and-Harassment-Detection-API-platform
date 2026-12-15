"""Detoxify `unbiased` (spec 12: unitary/unbiased-toxic-roberta). Install the `[bench]` extra."""

from collections.abc import Callable

from moderation_ml.eval.adapters.mapping import detoxify_label

Scorer = Callable[[list[str]], dict[str, list[float]]]


class DetoxifyAdapter:
    name = "detoxify"
    hub_id = "unitary/unbiased-toxic-roberta"

    def __init__(self, scorer: Scorer | None = None, device: str = "cpu", batch_size: int = 32):
        self._scorer = scorer
        self.device = device
        self.batch_size = batch_size
        self.version = "detoxify-unbiased"

    def _load(self) -> Scorer:
        if self._scorer is None:
            from importlib.metadata import version

            from detoxify import Detoxify

            # DECISION: the detoxify package's "unbiased" checkpoint is the spec's model; the
            # owner confirms it matches unitary/unbiased-toxic-roberta before the run.
            self._scorer = Detoxify("unbiased", device=self.device).predict
            self.version = f"detoxify-{version('detoxify')}-unbiased"
        return self._scorer

    def predict_texts(self, texts: list[str]) -> list[str]:
        score = self._load()
        out: list[str] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            res = score(chunk)
            out += [
                detoxify_label({k: float(v[j]) for k, v in res.items()}) for j in range(len(chunk))
            ]
        return out
