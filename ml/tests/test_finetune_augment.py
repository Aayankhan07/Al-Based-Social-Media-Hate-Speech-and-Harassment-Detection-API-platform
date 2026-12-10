"""RecDataset text handling: offline, no model download (a fake tokenizer)."""

from moderation_ml.schema import Record
from moderation_ml.train import finetune_xlmr as ft

TEXT = "you are a stupid idiot person"


class FakeTok:
    def __init__(self):
        self.seen: list[str] = []

    def __call__(self, text, truncation, max_length):
        self.seen.append(text)
        return {"input_ids": [0], "attention_mask": [1]}


def _rec(i: int, text: str = TEXT) -> Record:
    return Record(id=f"d:{i}", dataset="d", text=text, language="en", label="hate", split="train")


def test_dataset_normalises_text():
    tok = FakeTok()
    ft.RecDataset([_rec(0, "ka\u200bfir!!!!!")], tok, 32)[0]
    assert tok.seen == ["kafir!!!"]


def test_no_augmentation_by_default():
    tok = FakeTok()
    ds = ft.RecDataset([_rec(i) for i in range(50)], tok, 32)
    for i in range(50):
        ds[i]
    assert set(tok.seen) == {TEXT}


def test_adversarial_augmentation_hits_about_30_percent(monkeypatch):
    monkeypatch.setattr(ft, "normalize", lambda t: t)  # count attacks, not what survives them
    tok = FakeTok()
    ds = ft.RecDataset([_rec(i) for i in range(400)], tok, 32, augment=True)
    for i in range(400):
        ds[i]
    changed = sum(t != TEXT for t in tok.seen)
    assert 90 <= changed <= 150


def test_cli_flag_reaches_train_args(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(ft, "train", lambda a: captured.setdefault("args", a))
    monkeypatch.setattr(ft, "read_jsonl", lambda f: [])
    ft.main(["--data", str(tmp_path), "--augment", "adversarial"])
    assert captured["args"].augment == "adversarial"
