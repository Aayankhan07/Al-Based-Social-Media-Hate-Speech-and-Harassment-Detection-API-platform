import hashlib
import json

import numpy as np
from PIL import Image

from moderation_ml.image.memes import MemeRecord
from moderation_ml.train.finetune_meme import build_artifact


class FakeEncoder:
    def _vec(self, key: str) -> np.ndarray:
        rng = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))
        v = rng.normal(size=8).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode_images(self, images):
        return np.stack([self._vec(str(im.getpixel((0, 0)))) for im in images])

    def encode_texts(self, texts):
        # Same vector for every text: the vision head cannot read the label from the text,
        # so only the text branch (fake_text_proba) is informative and alpha must lean to it.
        return np.stack([self._vec("const") for _ in texts])

    def save(self, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text("{}")


def fake_text_proba(texts):
    return [
        {"hate": 0.9, "offensive": 0.03, "harassment": 0.02, "neutral": 0.05}
        if "bad" in t
        else {"hate": 0.05, "offensive": 0.03, "harassment": 0.02, "neutral": 0.9}
        for t in texts
    ]


def test_build_artifact(tmp_path):
    (tmp_path / "raw" / "d").mkdir(parents=True)
    recs = []
    for i in range(60):
        hateful = i % 2 == 0
        Image.new("RGB", (16, 16), (i, 0, 0)).save(tmp_path / "raw" / "d" / f"{i}.png")
        recs.append(
            MemeRecord(
                id=f"d:{i}",
                dataset="d",
                image=f"d/{i}.png",
                text=("bad words" if hateful else "nice day") if i % 5 else "",
                label="hate" if hateful else "neutral",
                split="train",
            )
        )
    out = tmp_path / "artifact"
    cfg = build_artifact(recs, tmp_path / "raw", FakeEncoder(), fake_text_proba, out, epochs=5)
    assert (out / "fusion_head.pt").exists() and (out / "clip" / "config.json").exists()
    saved = json.loads((out / "config.json").read_text())
    assert saved == cfg
    assert 0.0 <= cfg["alpha"] <= 1.0 and cfg["alpha"] >= 0.5  # text is informative here
    assert cfg["dim"] == 8 and cfg["n_train"] == 60
    assert json.loads((out / "labels.json").read_text()) == [
        "hate",
        "offensive",
        "harassment",
        "neutral",
    ]
