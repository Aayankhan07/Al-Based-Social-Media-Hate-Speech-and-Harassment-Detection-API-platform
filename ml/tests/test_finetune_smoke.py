from pathlib import Path

from moderation_ml.schema import Record
from moderation_ml.train.finetune_xlmr import TrainArgs, train

# DECISION: tiny-random-xlm-roberta (named in the plan) ships only a tokenizer, no weights.
TINY = "hf-internal-testing/tiny-xlm-roberta"


def tiny_records() -> list[Record]:
    return [
        Record(
            id=f"d:{i}",
            dataset="d",
            text=f"example {i}",
            language="en",
            label=["hate", "offensive", "harassment", "neutral"][i % 4],
            target_groups=["other"] if i % 4 == 0 else [],
            split="train" if i < 6 else "dev",
        )
        for i in range(8)
    ]


def test_train_smoke(tmp_path: Path):
    out = train(
        TrainArgs(
            backbone=TINY,
            records=tiny_records(),
            out_dir=tmp_path,
            epochs=1,
            batch_size=4,
            max_len=32,
            lr=1e-4,
            device="cpu",
        )
    )
    assert (out / "labels.json").exists() and (out / "config.json").exists()


def test_train_logs_progress(tmp_path: Path, capsys):
    train(
        TrainArgs(
            backbone=TINY,
            records=tiny_records(),
            out_dir=tmp_path,
            epochs=1,
            batch_size=2,
            max_len=32,
            device="cpu",
            log_every=1,
        )
    )
    out = capsys.readouterr().out
    assert "step 1/3" in out and "loss" in out and "eta" in out
    assert "epoch 0 dev macro-F1" in out
