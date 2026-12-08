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


def test_exported_model_accepts_any_batch_and_length(tmp_path: Path):
    """Regression: torch.export specialised batch=1 from a one-sentence sample, so the
    int8 model rejected a 64-text batch on Kaggle ('71 by 4544')."""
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
    out = export(hf, tmp_path / "onnx", version="text-tiny-2026.12.09-0000")
    quantize(out)
    for model_file in ("model.onnx", "model.fp32.onnx"):
        pred = OnnxPredictor(out, model_file=model_file)
        for n in (1, 3, 64):
            texts = [("word " * (1 + i % 37)).strip() for i in range(n)]
            probs = pred.predict_proba(texts)
            assert len(probs) == n and all(abs(sum(p.values()) - 1) < 1e-4 for p in probs)


def test_export_falls_back_when_dynamo_graph_fails_the_check(tmp_path: Path, monkeypatch):
    import moderation_ml.export.to_onnx as to_onnx

    real = to_onnx._torch_export
    used = []

    def flaky(model, enc, path, opset, dynamo):
        used.append(dynamo)
        if dynamo:
            raise RuntimeError("simulated: batch dimension specialised to 1")
        real(model, enc, path, opset, dynamo)

    monkeypatch.setattr(to_onnx, "_torch_export", flaky)
    hf = train(
        TrainArgs(backbone=TINY, records=tiny_records(), out_dir=tmp_path / "hf", epochs=1,
                  batch_size=4, max_len=32, device="cpu")
    )  # fmt: skip
    out = to_onnx.export(hf, tmp_path / "onnx", version="v")
    assert used == [True, False]
    assert len(OnnxPredictor(out).predict_proba(["a", "b c d e f g"])) == 2
