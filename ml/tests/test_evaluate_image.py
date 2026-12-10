import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from moderation_ml.eval.evaluate_image import auroc, compute_image_metrics, word_accuracy
from moderation_ml.export.register import make_version
from moderation_ml.image.fusion import FusionHead
from moderation_ml.image.memes import MemeRecord
from moderation_ml.image.predictor import MemePredictor


def _rec(i, ds, label):
    return MemeRecord(id=f"{ds}:{i}", dataset=ds, image=f"{ds}/{i}.png", label=label, split="dev")


def test_metrics_per_dataset():
    recs = [
        _rec(0, "a", "hate"),
        _rec(1, "a", "neutral"),
        _rec(2, "b", "offensive"),
        _rec(3, "b", "neutral"),
    ]
    probs = np.array(
        [
            [0.8, 0.1, 0.0, 0.1],
            [0.1, 0.1, 0.0, 0.8],
            [0.2, 0.6, 0.0, 0.2],
            [0.6, 0.1, 0.0, 0.3],  # wrong: neutral predicted as hate
        ]
    )
    m = compute_image_metrics(recs, probs)
    assert m["per_dataset"]["a"]["auroc"] == 1.0
    assert m["per_dataset"]["a"]["accuracy"] == 1.0
    assert m["per_dataset"]["b"]["accuracy"] == 0.5
    assert m["overall"]["n"] == 4


def test_auroc_single_class_is_none():
    assert auroc(np.array([1, 1]), np.array([0.2, 0.9])) is None


def test_word_accuracy():
    assert word_accuracy("یہ لوگ برے ہیں", "یہ لوگ ہیں") == 0.75
    assert word_accuracy("", "anything") == 1.0


def test_image_version(tmp_path: Path):
    (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "m").mkdir()
    v = make_version(
        "openai/clip-vit-base-patch32", tmp_path / "metrics.json", tmp_path / "m", detector="image"
    )
    assert v.startswith("image-clip-")


class _Enc:
    def encode_images(self, images):
        return np.ones((len(images), 8), dtype=np.float32) / 8**0.5

    def encode_texts(self, texts):
        return np.ones((len(texts), 8), dtype=np.float32) / 8**0.5


def test_meme_predictor_shape_and_normalised(tmp_path: Path):
    art = tmp_path / "art"
    art.mkdir()
    head = FusionHead(8, hidden=16)
    torch.save(head.state_dict(), art / "fusion_head.pt")
    (art / "config.json").write_text(json.dumps({"dim": 8, "hidden": 16, "alpha": 0.5}))
    (tmp_path / "raw" / "d").mkdir(parents=True)
    recs = []
    for i in range(3):
        Image.new("RGB", (8, 8)).save(tmp_path / "raw" / "d" / f"{i}.png")
        recs.append(
            MemeRecord(
                id=f"d:{i}",
                dataset="d",
                image=f"d/{i}.png",
                text="bad" if i else "",
                label="hate",
                split="dev",
            )
        )

    def tp(texts):
        return [{"hate": 0.7, "offensive": 0.1, "harassment": 0.1, "neutral": 0.1}] * len(texts)

    out = MemePredictor(art, _Enc(), tp).predict_proba(recs, tmp_path / "raw")
    assert out.shape == (3, 4)
    assert np.allclose(out.sum(1), 1.0, atol=1e-5)
