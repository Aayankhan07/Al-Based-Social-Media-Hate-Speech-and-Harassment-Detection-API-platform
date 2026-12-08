import argparse
import shutil
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def quantize(out_dir: Path) -> Path:
    src = out_dir / "model.onnx"
    fp32 = out_dir / "model.fp32.onnx"
    shutil.move(src, fp32)
    quantize_dynamic(str(fp32), str(src), weight_type=QuantType.QInt8)
    tok_dir = out_dir / "tokenizer"
    if tok_dir.exists():  # export() writes it; fail here, not at evaluation, if shapes broke
        from transformers import AutoTokenizer

        from moderation_ml.export.to_onnx import _check_shapes

        _check_shapes(src, AutoTokenizer.from_pretrained(tok_dir))
    return src


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    print(quantize(p.parse_args().dir))
