"""Meme metrics: AUROC (harmful vs neutral), macro-F1, accuracy; OCR word accuracy."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from moderation_ml.image.fusion import LABELS, NEUTRAL, harm_score
from moderation_ml.image.memes import MemeRecord, read_memes


def auroc(y_harm: np.ndarray, score: np.ndarray) -> float | None:
    if len(set(y_harm.tolist())) < 2:
        return None
    return float(roc_auc_score(y_harm, score))


def _block(y: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(1)
    present = sorted(set(y.tolist()))
    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "auroc": auroc((y != NEUTRAL).astype(int), harm_score(probs)),
    }


def compute_image_metrics(recs: list[MemeRecord], probs: np.ndarray) -> dict:
    y = np.array([LABELS.index(r.label) for r in recs])
    by_ds: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_ds[r.dataset].append(i)
    return {
        "overall": _block(y, probs),
        "per_dataset": {ds: _block(y[idx], probs[idx]) for ds, idx in sorted(by_ds.items())},
    }


def word_accuracy(ref: str, hyp: str) -> float:
    """Share of reference words that OCR found (multiset match, order ignored)."""
    ref_words = ref.split()
    if not ref_words:
        return 1.0
    found = Counter(hyp.split())
    hit = 0
    for w in ref_words:
        if found[w] > 0:
            found[w] -= 1
            hit += 1
    return hit / len(ref_words)


def ocr_word_accuracy(sample_csv: Path, data_root: Path, read_text) -> dict:
    """sample_csv: file,reference (hand-checked text in the image). read_text(path) -> str."""
    scores = []
    with open(sample_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            scores.append(word_accuracy(row["reference"], read_text(data_root / row["file"])))
    return {"n": len(scores), "word_accuracy": float(np.mean(scores)) if scores else None}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact", type=Path, default=Path("data/artifacts/image"))
    p.add_argument("--text-artifact", type=Path, default=Path("data/artifacts/text"))
    p.add_argument("--memes", type=Path, nargs="+", required=True)
    p.add_argument("--data-root", type=Path, default=Path("data/raw"))
    p.add_argument("--splits", default="dev,test")
    p.add_argument("--ocr-sample", type=Path, help="CSV file,reference for Urdu OCR accuracy")
    p.add_argument("--manifests", type=Path, default=Path("ml/data/manifests"))
    p.add_argument("--langid", help="langid artifact (default: the API's heuristic)")
    a = p.parse_args(argv)
    from moderation_api.langid import CharNgramLangId, HeuristicLangId

    from moderation_ml.export.onnx_predictor import OnnxPredictor
    from moderation_ml.export.register import make_version
    from moderation_ml.image.clip_embed import ClipEncoder
    from moderation_ml.image.predictor import MemePredictor

    pred = MemePredictor(
        a.artifact,
        ClipEncoder.from_pretrained(a.artifact / "clip"),
        OnnxPredictor(a.text_artifact).predict_proba,
        (CharNgramLangId(a.langid) if a.langid else HeuristicLangId()).detect,
    )
    out: dict = {"config": pred.cfg}
    recs_all = [r for f in a.memes for r in read_memes(f)]
    for split in a.splits.split(","):
        recs = [r for r in recs_all if r.split == split]
        if recs:
            out[split] = compute_image_metrics(recs, pred.predict_proba(recs, a.data_root))
    if a.ocr_sample:
        import easyocr

        reader = easyocr.Reader(pred.cfg["ocr_langs"], gpu=False)
        out["ocr_urdu"] = ocr_word_accuracy(
            a.ocr_sample, a.data_root, lambda p: " ".join(reader.readtext(str(p), detail=0))
        )
    (a.artifact / "metrics.json").write_text(json.dumps(out, indent=2))
    version = make_version(
        "openai/clip-vit-base-patch32", a.artifact / "metrics.json", a.manifests, detector="image"
    )
    (a.artifact / "version.txt").write_text(version + "\n")
    print(version, json.dumps({k: v for k, v in out.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
