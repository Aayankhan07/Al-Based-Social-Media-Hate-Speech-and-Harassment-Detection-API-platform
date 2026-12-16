import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from moderation_ml.image.calibrate import calibrate, fit_temperature
from moderation_ml.image.fusion import FusionHead
from moderation_ml.image.memes import MemeRecord
from moderation_ml.image.predictor import MemePredictor


class _Enc:
    def encode_images(self, images):
        return np.ones((len(images), 8), dtype=np.float32) / 8**0.5

    def encode_texts(self, texts):
        return np.ones((len(texts), 8), dtype=np.float32) / 8**0.5


def test_fit_temperature_softens_an_overconfident_model():
    # Always 10 logits sure, right only 70% of the time.
    y = np.array([0] * 70 + [3] * 30)
    logits = np.tile([10.0, -5.0, -5.0, 0.0], (100, 1))
    t = fit_temperature(logits, y)
    p = np.exp(logits / t) / np.exp(logits / t).sum(1, keepdims=True)
    assert t > 3
    assert 0.6 < p[0, 0] < 0.8


def _artifact(tmp_path: Path, bias, **cfg) -> Path:
    art = tmp_path / "art"
    (art / "clip").mkdir(parents=True)
    head = FusionHead(8, hidden=16)
    with torch.no_grad():
        head.net[-1].weight.zero_()
        head.net[-1].bias.copy_(torch.tensor(bias))
    torch.save(head.state_dict(), art / "fusion_head.pt")
    (art / "config.json").write_text(json.dumps({"dim": 8, "hidden": 16, "alpha": 0.0, **cfg}))
    (art / "version.txt").write_text("image-old\n")
    (art / "metrics.json").write_text("{}")
    return art


def _recs(tmp_path: Path, labels, split="dev") -> list[MemeRecord]:
    (tmp_path / "raw").mkdir(exist_ok=True)
    out = []
    for i, label in enumerate(labels):
        Image.new("RGB", (8, 8)).save(tmp_path / "raw" / f"{i}.png")
        out.append(
            MemeRecord(
                id=f"d:{i}", dataset="d", image=f"{i}.png", text="x", label=label, split=split
            )
        )
    return out


def test_calibrate_writes_a_new_artifact_and_leaves_the_old_one(tmp_path: Path):
    art = _artifact(tmp_path, [10.0, -5.0, -5.0, 0.0])
    before = (art / "config.json").read_text()
    recs = _recs(tmp_path, ["hate"] * 7 + ["neutral"] * 3)
    settings = {"alpha_by_language": {"ur": 0.7}, "ocr_min_conf": 0.1}
    cfg = calibrate(art, tmp_path / "new", recs, tmp_path / "raw", _Enc(), settings)
    assert cfg["temperature"] > 3
    assert json.loads((tmp_path / "new" / "config.json").read_text()) == cfg
    assert cfg["alpha_by_language"] == {"ur": 0.7} and cfg["ocr_min_conf"] == 0.1
    assert (art / "config.json").read_text() == before
    # The old version and metrics must not travel with a changed model.
    assert not (tmp_path / "new" / "version.txt").exists()
    assert not (tmp_path / "new" / "metrics.json").exists()


def test_predictor_matches_serving_temperature_and_text_share(tmp_path: Path):
    art = _artifact(
        tmp_path, [0.0, 0.0, 0.0, 9.0], temperature=3.0, alpha_by_language={"ur-Latn": 0.7}
    )
    recs = _recs(tmp_path, ["hate"])

    def tp(texts):
        return [{"hate": 0.9, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1}] * len(texts)

    en = MemePredictor(art, _Enc(), tp, lambda t: "en").predict_proba(recs, tmp_path / "raw")[0]
    ur = MemePredictor(art, _Enc(), tp, lambda t: "ur-Latn").predict_proba(recs, tmp_path / "raw")
    expected = np.exp(3.0) / (np.exp(3.0) + 3)
    assert np.isclose(en[3], expected, atol=1e-4)
    assert np.isclose(ur[0][0], 0.7 * 0.9 + 0.3 * (1 - expected) / 3, atol=1e-4)
