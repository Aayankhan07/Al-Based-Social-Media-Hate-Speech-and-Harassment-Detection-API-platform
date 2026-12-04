import json
from pathlib import Path

from moderation_ml.export.onnx_predictor import OnnxPredictor
from moderation_ml.export.quantize import quantize
from moderation_ml.export.register import make_version
from moderation_ml.export.to_onnx import export
from moderation_ml.train.finetune_xlmr import TrainArgs, train
from tests.test_finetune_smoke import TINY, tiny_records


def test_export_quantize_predict(tmp_path: Path):
    hf = train(
        TrainArgs(
            backbone=TINY,
            records=tiny_records(),
            out_dir=tmp_path / "hf",
            epochs=1,
            batch_size=4,
            max_len=32,
            device="cpu",
        )
    )
    out = export(hf, tmp_path / "onnx", version="text-tiny-2026.12.05-0000")
    quantize(out)
    assert (out / "model.onnx").exists() and (out / "model.fp32.onnx").exists()
    assert (out / "tokenizer" / "tokenizer.json").exists()
    pred = OnnxPredictor(out)
    probs = pred.predict_proba(["hello", "world"])
    assert len(probs) == 2 and abs(sum(probs[0].values()) - 1) < 1e-4
    labels = json.loads((out / "labels.json").read_text())
    assert labels == ["hate", "offensive", "harassment", "neutral"]


def test_make_version(tmp_path: Path):
    (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "a.sha256").write_text("abc")
    v = make_version("xlm-roberta-base", tmp_path / "metrics.json", tmp_path / "m")
    parts = v.split("-")
    assert parts[:2] == ["text", "xlmr"] and len(parts[-1]) == 4
