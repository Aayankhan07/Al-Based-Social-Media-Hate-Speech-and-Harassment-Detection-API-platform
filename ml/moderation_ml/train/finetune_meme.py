"""Train the meme fusion head on frozen CLIP embeddings and write artifacts/image/.

CPU is enough: CLIP is only run forward once per image (cached), the head is a small MLP.
"""

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from moderation_ml.data.split import SEED
from moderation_ml.image.clip_embed import ClipEncoder, embed_records
from moderation_ml.image.fusion import (
    LABELS,
    NEUTRAL,
    head_proba,
    proba_matrix,
    train_head,
    tune_alpha,
)
from moderation_ml.image.memes import MemeRecord, read_memes

TextProba = Callable[[list[str]], list[dict[str, float]]]


def _text_probs(texts: list[str], text_proba: TextProba) -> tuple[np.ndarray, np.ndarray]:
    has = np.array([bool(t.strip()) for t in texts])
    probs = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    idx = np.flatnonzero(has)
    if len(idx):
        probs[idx] = proba_matrix(text_proba([texts[i] for i in idx]))
    return probs, has


def build_artifact(
    records: list[MemeRecord],
    data_root: Path,
    encoder,
    text_proba: TextProba,
    out_dir: Path,
    *,
    epochs: int = 30,
    holdout: float = 0.1,
    seed: int = SEED,
    hidden: int = 512,
    cache: Path | None = None,
) -> dict:
    train = [r for r in records if r.split == "train"]
    img, txt = embed_records(train, data_root, encoder, cache=cache)
    img = img.astype(np.float32, copy=False)
    txt = txt.astype(np.float32, copy=False)
    y = np.array([LABELS.index(r.label) for r in train])

    # DECISION: alpha is tuned on a hold-out of train, so dev-seen AUROC is not tuned on itself.
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    n_hold = max(1, int(len(train) * holdout))
    hold, fit = np.array(order[:n_hold]), np.array(order[n_hold:])
    head = train_head(img[fit], txt[fit], y[fit], epochs=epochs, seed=seed, hidden=hidden)
    tp, has = _text_probs([train[i].text for i in hold], text_proba)
    hp = head_proba(head, img[hold], txt[hold])
    # tune_alpha needs both harmful and neutral rows in the hold-out; otherwise keep the default.
    n_neutral = int((y[hold] == NEUTRAL).sum())
    alpha = tune_alpha(tp, hp, has, y[hold]) if 0 < n_neutral < len(hold) else 0.5

    head = train_head(img, txt, y, epochs=epochs, seed=seed, hidden=hidden)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), out_dir / "fusion_head.pt")
    encoder.save(out_dir / "clip")
    cfg = {
        "dim": int(img.shape[1]),
        "hidden": hidden,
        "alpha": alpha,
        "labels": list(LABELS),
        "ocr_langs": ["ur", "en"],
        "ocr_max_side": 1024,
        "clip_size": 224,
        "n_train": len(train),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (out_dir / "labels.json").write_text(json.dumps(list(LABELS)))
    return cfg


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--memes", type=Path, nargs="+", required=True, help="meme .jsonl files")
    p.add_argument("--data-root", type=Path, default=Path("data/raw"))
    p.add_argument("--text-artifact", type=Path, default=Path("data/artifacts/text"))
    p.add_argument("--clip", default="openai/clip-vit-base-patch32")
    p.add_argument("--out", type=Path, default=Path("data/artifacts/image"))
    p.add_argument("--cache", type=Path, default=Path("data/processed/memes/emb_train.npz"))
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args(argv)
    from moderation_ml.export.onnx_predictor import OnnxPredictor

    recs = [r for f in a.memes for r in read_memes(f)]
    text = OnnxPredictor(a.text_artifact)
    cfg = build_artifact(
        recs,
        a.data_root,
        ClipEncoder.from_pretrained(a.clip),
        text.predict_proba,
        a.out,
        epochs=a.epochs,
        cache=a.cache,
    )
    print(json.dumps(cfg))


if __name__ == "__main__":
    main()
