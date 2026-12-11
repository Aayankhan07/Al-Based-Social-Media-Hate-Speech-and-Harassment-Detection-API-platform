import torch
from torch import nn

from moderation_ml.schema import Record
from moderation_ml.train import finetune_xlmr as ft


class FakeTok:
    def __call__(self, text, truncation=True, max_length=256):
        return {"input_ids": [0, 5, 2], "attention_mask": [1, 1, 1]}


def _rec(i, dataset="review", source="overturned"):
    return Record(
        id=f"r{i}",
        dataset=dataset,
        text=f"text {i}",
        language="en",
        label="hate",
        split="train",
        source_label=source,
    )


def test_weighted_ce_matches_plain_ce_with_unit_weights():
    torch.manual_seed(0)
    logits, labels = torch.randn(6, 4), torch.tensor([0, 1, 2, 3, 0, 1])
    class_w = torch.tensor([1.5, 0.5, 1.0, 1.0])
    expected = nn.CrossEntropyLoss(weight=class_w)(logits, labels)
    got = ft.weighted_ce(logits, labels, class_w, torch.ones(6))
    assert torch.allclose(got, expected)


def test_weight_two_counts_like_a_duplicate():
    torch.manual_seed(1)
    logits, labels = torch.randn(2, 4), torch.tensor([0, 3])
    class_w = torch.ones(4)
    doubled = ft.weighted_ce(logits, labels, class_w, torch.tensor([2.0, 1.0]))
    dup = nn.CrossEntropyLoss(weight=class_w)(logits[[0, 0, 1]], labels[[0, 0, 1]])
    assert torch.allclose(doubled, dup)


def test_dataset_items_carry_weights():
    ds = ft.RecDataset([_rec(0), _rec(1, source="agreed"), _rec(2, "davidson", "")], FakeTok(), 32)
    assert [ds[i]["weight"] for i in range(3)] == [2.0, 1.0, 1.0]
