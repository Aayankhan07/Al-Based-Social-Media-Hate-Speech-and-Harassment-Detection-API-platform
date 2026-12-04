import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer

from moderation_ml.train.finetune_xlmr import TextClassifier


def export(hf_dir: Path, out_dir: Path, version: str, opset: int = 17) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(hf_dir)
    model = TextClassifier(str(hf_dir))
    heads = torch.load(hf_dir / "heads.pt", map_location="cpu")
    model.label_head.load_state_dict(heads["label_head"])
    model.target_head.load_state_dict(heads["target_head"])
    model.eval()
    enc = tok(["export sample"], return_tensors="pt", padding=True)
    torch.onnx.export(
        model,
        (enc["input_ids"], enc["attention_mask"]),
        out_dir / "model.onnx",
        input_names=["input_ids", "attention_mask"],
        output_names=["label_logits", "target_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "label_logits": {0: "batch"},
            "target_logits": {0: "batch"},
        },
        opset_version=opset,
    )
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
