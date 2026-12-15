"""Our own models, through the same normalising predictor evaluate.py uses."""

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

    def predict_texts(self, texts: list[str]) -> list[str]:
        return self._pred.predict_texts(texts)
