import argparse
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from moderation_api.normalize import normalize
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from moderation_ml.data.export_review import record_weight
from moderation_ml.eval.adversarial import random_attack
from moderation_ml.schema import LABELS, TARGET_GROUPS, Record, read_jsonl

SEED = 20261205


@dataclass
class TrainArgs:
    backbone: str = "xlm-roberta-base"
    records: list[Record] = field(default_factory=list)
    out_dir: Path = Path("ml/artifacts/text-hf/run")
    epochs: int = 3
    batch_size: int = 32
    max_len: int = 256
    lr: float = 2e-5
    target_loss_weight: float = 0.5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    patience: int = 1
    log_every: int = 200
    # Mixed precision (fp16) on CUDA: about 2x faster on a T4; ignored on CPU.
    amp: bool = True
    # "adversarial": a random attack from the robustness suite on this share of training
    # items, drawn afresh every epoch (spec 08, Defence).
    augment: str = "none"
    augment_rate: float = 0.3


class TextClassifier(nn.Module):
    def __init__(self, backbone: str, n_labels: int = 4, n_targets: int = 9) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.label_head = nn.Linear(h, n_labels)
        self.target_head = nn.Linear(h, n_targets)

    def forward(self, input_ids, attention_mask):
        x = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        x = self.drop(x)
        return self.label_head(x), self.target_head(x)


class RecDataset(Dataset):
    def __init__(
        self,
        recs: list[Record],
        tok,
        max_len: int,
        augment: bool = False,
        augment_rate: float = 0.3,
        seed: int = SEED,
    ) -> None:
        self.recs, self.tok, self.max_len = recs, tok, max_len
        self.augment, self.augment_rate = augment, augment_rate
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.recs)

    def model_text(self, r: Record) -> str:
        """What the model sees: optionally attacked (training only), always normalised the
        way the API normalises before inference."""
        text = r.text
        if self.augment and self.rng.random() < self.augment_rate:
            text = random_attack(text, r.language, self.rng)
        return normalize(text)

    def __getitem__(self, i):
        r = self.recs[i]
        enc = self.tok(self.model_text(r), truncation=True, max_length=self.max_len)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": LABELS.index(r.label),
            "targets": [1.0 if t in r.target_groups else 0.0 for t in TARGET_GROUPS],
            # Other sets name a target only sometimes; where they do, it is worth learning.
            "has_targets": 1.0
            if r.target_groups or r.dataset in ("hatexplain", "own", "review")
            else 0.0,
            "weight": record_weight(r),
        }


def collate(tok):
    def _c(batch):
        enc = tok.pad(
            {
                "input_ids": [b["input_ids"] for b in batch],
                "attention_mask": [b["attention_mask"] for b in batch],
            },
            return_tensors="pt",
        )
        enc["label"] = torch.tensor([b["label"] for b in batch])
        enc["targets"] = torch.tensor([b["targets"] for b in batch])
        enc["has_targets"] = torch.tensor([b["has_targets"] for b in batch])
        enc["weight"] = torch.tensor([b["weight"] for b in batch], dtype=torch.float)
        return enc

    return _c


def class_weights(recs: list[Record]) -> torch.Tensor:
    counts = torch.tensor(
        [sum(1 for r in recs if r.label == lbl) for lbl in LABELS], dtype=torch.float
    )
    w = 1.0 / torch.sqrt(counts.clamp(min=1))
    return w / w.mean()


def weighted_ce(logits, labels, class_w, sample_w):
    """Class-weighted cross-entropy with per-sample weights (spec 09: overturned items x2).

    Normalised like nn.CrossEntropyLoss(weight=class_w), so unit sample weights change nothing.
    """
    per = nn.functional.cross_entropy(logits, labels, weight=class_w, reduction="none")
    return (per * sample_w).sum() / (class_w[labels] * sample_w).sum()


@torch.no_grad()
def evaluate_macro_f1(model, loader, device) -> float:
    from sklearn.metrics import f1_score

    model.eval()
    ys, ps = [], []
    for b in loader:
        logits, _ = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        ps += logits.argmax(-1).cpu().tolist()
        ys += b["label"].tolist()
    return float(f1_score(ys, ps, average="macro", labels=list(range(4)), zero_division=0))


def train(a: TrainArgs) -> Path:
    random.seed(SEED)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(a.backbone)
    model = TextClassifier(a.backbone).to(a.device)
    tr = [r for r in a.records if r.split == "train"]
    dv = [r for r in a.records if r.split == "dev"]
    augment = a.augment == "adversarial"
    tl = DataLoader(
        RecDataset(tr, tok, a.max_len, augment=augment, augment_rate=a.augment_rate),
        batch_size=a.batch_size,
        shuffle=True,
        collate_fn=collate(tok),
    )
    dl = DataLoader(
        RecDataset(dv, tok, a.max_len), batch_size=a.batch_size, collate_fn=collate(tok)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = max(1, a.epochs * math.ceil(len(tr) / a.batch_size))
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    class_w = class_weights(tr).to(a.device)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    best, bad = -1.0, 0
    a.out_dir.mkdir(parents=True, exist_ok=True)
    use_amp = a.amp and a.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    per_epoch = len(tl)
    print(f"train {len(tr)} dev {len(dv)} | {per_epoch} steps/epoch | amp {use_amp}", flush=True)
    for epoch in range(a.epochs):
        model.train()
        t0, running = time.perf_counter(), 0.0
        for step, b in enumerate(tl, start=1):
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits, tlogits = model(
                    b["input_ids"].to(a.device), b["attention_mask"].to(a.device)
                )
                loss = weighted_ce(
                    logits.float(), b["label"].to(a.device), class_w, b["weight"].to(a.device)
                )
                tloss = bce(tlogits.float(), b["targets"].to(a.device)).mean(-1)
                loss = loss + a.target_loss_weight * (tloss * b["has_targets"].to(a.device)).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad()
            running += loss.item()
            if step % a.log_every == 0 or step == per_epoch:
                rate = step / (time.perf_counter() - t0)
                eta = (per_epoch - step) / rate / 60
                print(
                    f"epoch {epoch} step {step}/{per_epoch} loss {running / step:.4f} "
                    f"{rate:.1f} it/s eta {eta:.1f} min",
                    flush=True,
                )
        f1 = evaluate_macro_f1(model, dl, a.device) if dv else 0.0
        print(f"epoch {epoch} dev macro-F1 {f1:.4f}", flush=True)
        if f1 > best:
            best, bad = f1, 0
            model.encoder.save_pretrained(a.out_dir)
            tok.save_pretrained(a.out_dir)
            torch.save(
                {
                    "label_head": model.label_head.state_dict(),
                    "target_head": model.target_head.state_dict(),
                },
                a.out_dir / "heads.pt",
            )
            # Written with every kept epoch so an interrupted run still exports.
            (a.out_dir / "labels.json").write_text(json.dumps(list(LABELS)))
            (a.out_dir / "targets.json").write_text(json.dumps(list(TARGET_GROUPS)))
        else:
            bad += 1
            if bad > a.patience:
                break
    args = {k: str(v) for k, v in a.__dict__.items() if k != "records"}
    (a.out_dir / "train_args.json").write_text(json.dumps(args | {"best_dev_macro_f1": best}))
    return a.out_dir


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="xlm-roberta-base")
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("ml/artifacts/text-hf/run"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--augment", choices=["none", "adversarial"], default="none")
    x = p.parse_args(argv)
    recs = [r for f in sorted(x.data.glob("*.jsonl")) for r in read_jsonl(f)]
    train(
        TrainArgs(
            backbone=x.backbone,
            records=recs,
            out_dir=x.out,
            epochs=x.epochs,
            batch_size=x.batch_size,
            max_len=x.max_len,
            lr=x.lr,
            augment=x.augment,
        )
    )


if __name__ == "__main__":
    main()
