import argparse
import shutil
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def quantize(out_dir: Path) -> Path:
    src = out_dir / "model.onnx"
    fp32 = out_dir / "model.fp32.onnx"
    shutil.move(src, fp32)
    quantize_dynamic(str(fp32), str(src), weight_type=QuantType.QInt8)
    return src


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    print(quantize(p.parse_args().dir))
