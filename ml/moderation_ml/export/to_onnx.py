import argparse
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer

from moderation_ml.train.finetune_xlmr import TextClassifier

# A two-sentence sample of different lengths: torch.export specialises any dimension
# whose sample size is 1, which would freeze the batch size of the exported graph.
_SAMPLE = ["export sample", "a longer export sample sentence with more tokens in it"]


def _check_shapes(onnx_path: Path, tok) -> None:
    """Fail fast unless the graph accepts batches of 1, 3 and 64 with mixed lengths."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for n in (1, 3, 64):
        texts = [("word " * (1 + i % 37)).strip() for i in range(n)]
        enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="np")
        feeds = {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")}
        logits, tlogits = sess.run(None, feeds)
        if logits.shape != (n, 4) or tlogits.shape[0] != n:
            raise RuntimeError(f"bad output shape {logits.shape} for batch {n}")


def _torch_export(model, enc, path: Path, opset: int, dynamo: bool) -> None:
    args = (enc["input_ids"], enc["attention_mask"])
    names = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["label_logits", "target_logits"],
        "opset_version": opset,
    }
    if dynamo:
        batch = torch.export.Dim("batch", min=1, max=4096)
        seq = torch.export.Dim("seq", min=2, max=512)
        dims = {0: batch, 1: seq}
        torch.onnx.export(model, args, path, dynamo=True, dynamic_shapes=(dims, dims), **names)
    else:
        axes = {0: "batch", 1: "seq"}
        torch.onnx.export(
            model,
            args,
            path,
            dynamo=False,
            dynamic_axes={
                "input_ids": axes,
                "attention_mask": axes,
                "label_logits": {0: "batch"},
                "target_logits": {0: "batch"},
            },
            **names,
        )


def export(hf_dir: Path, out_dir: Path, version: str, opset: int = 18) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(hf_dir)
    model = TextClassifier(str(hf_dir))
    heads = torch.load(hf_dir / "heads.pt", map_location="cpu")
    model.label_head.load_state_dict(heads["label_head"])
    model.target_head.load_state_dict(heads["target_head"])
    model.eval()
    enc = tok(_SAMPLE, return_tensors="pt", padding=True)
    path = out_dir / "model.onnx"
    errors = []
    # The dynamo exporter is the default in current PyTorch; the TorchScript exporter is the
    # fallback for versions where the dynamo graph does not keep dynamic shapes.
    for dynamo in (True, False):
        for stale in out_dir.glob("model.onnx*"):
            stale.unlink()
        try:
            _torch_export(model, enc, path, opset, dynamo)
            _check_shapes(path, tok)
            print(f"exported with {'dynamo' if dynamo else 'torchscript'} exporter, opset {opset}")
            break
        except Exception as e:  # noqa: BLE001 - report every exporter's failure below
            errors.append(f"{'dynamo' if dynamo else 'torchscript'}: {type(e).__name__}: {e}")
    else:
        raise RuntimeError("ONNX export failed the shape check:\n" + "\n".join(errors))
    tok.save_pretrained(out_dir / "tokenizer")
    for f in ("labels.json", "targets.json"):
        shutil.copy(hf_dir / f, out_dir / f)
    (out_dir / "version.txt").write_text(version)
    return out_dir


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("artifacts/text"))
    p.add_argument("--version", required=True)
    a = p.parse_args(argv)
    print(export(a.hf, a.out, a.version))


if __name__ == "__main__":
    main()
