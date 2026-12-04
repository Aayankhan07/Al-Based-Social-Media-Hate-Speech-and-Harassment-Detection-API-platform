import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class OnnxPredictor:
    def __init__(
        self, d: Path, threads: int = 2, max_len: int = 256, model_file: str = "model.onnx"
    ) -> None:
        self.labels = json.loads((d / "labels.json").read_text())
        self.tok = AutoTokenizer.from_pretrained(d / "tokenizer")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(
            str(d / model_file), so, providers=["CPUExecutionProvider"]
        )
        self.max_len = max_len

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        enc = self.tok(
            texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="np"
        )
        feeds = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        logits, _ = self.sess.run(None, feeds)
        return [dict(zip(self.labels, map(float, row), strict=True)) for row in _softmax(logits)]

    def predict_texts(self, texts: list[str]) -> list[str]:
        return [max(p, key=p.get) for p in self.predict_proba(texts)]
