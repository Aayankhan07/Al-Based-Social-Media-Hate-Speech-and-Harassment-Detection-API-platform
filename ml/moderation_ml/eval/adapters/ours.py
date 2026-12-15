"""Our own models, through the same normalising predictor evaluate.py uses."""

import hashlib
from pathlib import Path

from moderation_ml.eval.evaluate import load_predictor


class OursAdapter:
    hub_id = None

    def __init__(self, name: str, kind: str, artifact: Path, model_file: str = "model.onnx"):
        self.name = name
        # DECISION: our systems normalise first, as the API does; external systems get raw text.
        self._pred = load_predictor(kind, artifact, model_file)
        vf = artifact / "version.txt"
        self.version = vf.read_text().strip() if vf.exists() else artifact.name
        if kind == "tfidf":
            # DECISION: the baseline's version.txt is the constant "text-tfidf-baseline", so two
            # different models would share cache lines. Only the baseline gets the model hash:
            # the version of "ours" keys cached runs that are already recorded.
            digest = hashlib.sha256((artifact / "model.joblib").read_bytes()).hexdigest()
            self.version = f"{self.version}-{digest[:8]}"

    def predict_texts(self, texts: list[str]) -> list[str]:
        return self._pred.predict_texts(texts)
