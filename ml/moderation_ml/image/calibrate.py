"""Makes a new image artifact from an existing one: fits the confidence temperature on the dev
split and stores the serving settings (text share per language, OCR limits) in config.json.

The weights do not change. Run evaluate_image on the result to write its metrics and version.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from moderation_ml.image.clip_embed import ClipEncoder, embed_records
from moderation_ml.image.fusion import LABELS, FusionHead, head_logits, softmax
from moderation_ml.image.memes import MemeRecord, read_memes


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature with the lowest negative log-likelihood (grid 0.5 to 20). It rescales
    confidence only: the predicted label never changes."""
    rows = np.arange(len(y))

    def nll(t: float) -> float:
        return float(-np.log(np.clip(softmax(logits / t)[rows, y], 1e-12, 1)).mean())

    return round(float(min(np.geomspace(0.5, 20, 200), key=nll)), 2)


def calibrate(
    artifact: Path,
    out: Path,
    recs: list[MemeRecord],
    data_root: Path,
    encoder,
    settings: dict,
) -> dict:
    cfg = json.loads((artifact / "config.json").read_text())
    head = FusionHead(cfg["dim"], hidden=cfg["hidden"])
    head.load_state_dict(torch.load(artifact / "fusion_head.pt", weights_only=True))
    head.eval()
    dev = [r for r in recs if r.split == "dev"]
    img, txt = embed_records(dev, data_root, encoder)
    y = np.array([LABELS.index(r.label) for r in dev])
    cfg = {**cfg, "temperature": fit_temperature(head_logits(head, img, txt), y), **settings}
    # The old metrics and version describe the old behaviour, so they are not copied.
    shutil.copytree(artifact, out, ignore=shutil.ignore_patterns("metrics.json", "version.txt"))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", type=Path, default=Path("data/artifacts/image"))
    p.add_argument("--out", type=Path, required=True, help="new directory; must not exist")
    p.add_argument("--memes", type=Path, nargs="+", required=True)
    p.add_argument("--data-root", type=Path, default=Path("data/raw"))
    p.add_argument("--settings", type=json.loads, default={}, help="JSON merged into config.json")
    a = p.parse_args(argv)
    recs = [r for f in a.memes for r in read_memes(f)]
    enc = ClipEncoder.from_pretrained(a.artifact / "clip")
    print(json.dumps(calibrate(a.artifact, a.out, recs, a.data_root, enc, a.settings), indent=2))


if __name__ == "__main__":
    main()
