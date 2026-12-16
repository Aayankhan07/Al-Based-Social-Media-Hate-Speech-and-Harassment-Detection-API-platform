"""Fused meme probabilities from an artifacts/image directory (evaluation side)."""

import json
from pathlib import Path

import numpy as np
import torch

from moderation_ml.image.clip_embed import embed_records
from moderation_ml.image.fusion import FusionHead, fuse, head_proba, proba_matrix
from moderation_ml.image.memes import MemeRecord


class MemePredictor:
    def __init__(self, artifact: Path, encoder, text_proba, detect_language=None) -> None:
        self.cfg = json.loads((artifact / "config.json").read_text())
        self.head = FusionHead(self.cfg["dim"], hidden=self.cfg["hidden"])
        self.head.load_state_dict(torch.load(artifact / "fusion_head.pt", weights_only=True))
        self.head.eval()
        self.encoder, self.text_proba = encoder, text_proba
        self.detect_language = detect_language

    def predict_proba(
        self, recs: list[MemeRecord], data_root: Path, cache: Path | None = None
    ) -> np.ndarray:
        img, txt = embed_records(recs, data_root, self.encoder, cache=cache)
        hp = head_proba(self.head, img, txt, self.cfg.get("temperature", 1.0))
        texts = [r.text for r in recs]
        has = np.array([bool(t.strip()) for t in texts])
        tp = np.zeros_like(hp)
        idx = np.flatnonzero(has)
        if len(idx):
            tp[idx] = proba_matrix(self.text_proba([texts[i] for i in idx]))
        return fuse(tp, hp, has, np.array([self._alpha(t) for t in texts]))

    def _alpha(self, text: str) -> float:
        # Same rule as text_share() in the API's image_utils.py.
        by_lang = self.cfg.get("alpha_by_language", {})
        lang = self.detect_language(text) if by_lang and self.detect_language else None
        return by_lang.get(lang, self.cfg["alpha"])
