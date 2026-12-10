import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from moderation_api.detectors.base import (
    DetectorInput,
    DetectorOutput,
    Explanation,
    Label,
    TargetGroup,
)
from moderation_api.detectors.explain import map_spans, occlusion_spans
from moderation_api.normalize import normalize_with_map


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class OnnxTextDetector:
    name = "text"

    def __init__(
        self,
        path: str,
        threads: int = 2,
        model_file: str = "model.onnx",
        max_len: int = 256,
        defer_explanations: bool = False,
    ) -> None:
        self.path = Path(path)
        self.threads, self.model_file, self.max_len = threads, model_file, max_len
        self.defer_explanations = defer_explanations
        self.version = ""
        self._sess = None

    def load(self) -> None:
        self.version = (self.path / "version.txt").read_text().strip()
        self.labels: list[Label] = json.loads((self.path / "labels.json").read_text())
        self.targets: list[TargetGroup] = json.loads((self.path / "targets.json").read_text())
        self.tok = Tokenizer.from_file(str(self.path / "tokenizer" / "tokenizer.json"))
        self.tok.enable_truncation(self.max_len)
        # DECISION: pad with the model's own pad token (XLM-R: "<pad>" = 1); the tokenizers
        # default ("[PAD]" = 0) is XLM-R's <s> token.
        pad = "<pad>" if self.tok.token_to_id("<pad>") is not None else "[PAD]"
        self.tok.enable_padding(pad_id=self.tok.token_to_id(pad) or 0, pad_token=pad)
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        self._sess = ort.InferenceSession(
            str(self.path / self.model_file), so, providers=["CPUExecutionProvider"]
        )

    def health(self) -> bool:
        return self._sess is not None

    def _run(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        encs = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        logits, tlogits = self._sess.run(None, {"input_ids": ids, "attention_mask": mask})
        return _softmax(logits), 1 / (1 + np.exp(-tlogits))

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        texts = [i.normalized_text or i.text or "" for i in inps]
        probs, tprobs = self._run(texts)
        outs = []
        for inp, p, tp in zip(inps, probs, tprobs, strict=True):
            scores = {lbl: float(v) for lbl, v in zip(self.labels, p, strict=True)}
            label = max(scores, key=scores.get)
            targets = (
                [t for t, v in zip(self.targets, tp, strict=True) if v > 0.5]
                # DECISION (spec 02, Phase 2): target groups only for hate; the target head is
                # trained on hate rationales and named groups on plain insults.
                if label == "hate"
                else []
            )
            if label == "neutral":
                expl = Explanation(method="none", normalized_text=inp.normalized_text)
            elif self.defer_explanations:
                expl = Explanation(method="pending", normalized_text=inp.normalized_text)
            else:
                expl = self._occlusion(inp, label)
            outs.append(
                DetectorOutput(
                    label=label,
                    scores=scores,
                    target_groups=targets,
                    explanation=expl,
                    model_version=self.version,
                    language=inp.language,
                )
            )
        return outs

    def _occlusion(self, inp: DetectorInput, label: str) -> Explanation:
        """Occlude words of the normalised text (what the model saw), then map the spans back
        to the original text through the OffsetMap."""
        original = inp.text or ""
        normalized, omap = normalize_with_map(original)
        spans = occlusion_spans(normalized, label, self.labels, self._run)
        return Explanation(
            method="occlusion",
            spans=map_spans(spans, omap, original),
            normalized_text=normalized,
        )

    def explain(self, inp: DetectorInput, out: DetectorOutput) -> Explanation:
        """Compute the explanation predict() deferred (spans refer to the original text)."""
        if out.label == "neutral":
            return Explanation(method="none", normalized_text=inp.normalized_text)
        return self._occlusion(inp, out.label)

    def predict(self, inp: DetectorInput) -> DetectorOutput:
        return self.predict_batch([inp])[0]
