"""Build a tiny ONNX text artifact for API tests.

Needs the ml package installed (`pip install -e ml`). Usage:
    python tests/fixtures/build_tiny_artifact.py <out_dir>
Then: export TINY_TEXT_ARTIFACT=<out_dir>
"""

import sys
import tempfile
from pathlib import Path

from moderation_ml.export.quantize import quantize
from moderation_ml.export.to_onnx import export
from moderation_ml.schema import Record
from moderation_ml.train.finetune_xlmr import TrainArgs, train

TINY = "hf-internal-testing/tiny-xlm-roberta"
LABELS = ["hate", "offensive", "harassment", "neutral"]


def build(out_dir: Path) -> Path:
    recs = [
        Record(
            id=f"d:{i}",
            dataset="d",
            text=f"example {i}",
            language="en",
            label=LABELS[i % 4],
            split="train" if i < 6 else "dev",
        )
        for i in range(8)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        hf = train(
            TrainArgs(
                backbone=TINY,
                records=recs,
                out_dir=Path(tmp) / "hf",
                epochs=1,
                batch_size=4,
                max_len=32,
                device="cpu",
            )
        )
        export(hf, out_dir, version="text-tiny-2026.12.05-0000")
    quantize(out_dir)
    return out_dir


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
