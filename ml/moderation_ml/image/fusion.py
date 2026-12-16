"""Fusion head over frozen CLIP embeddings, and late fusion with the text detector."""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from moderation_ml.data.split import SEED

LABELS = ("hate", "offensive", "harassment", "neutral")
NEUTRAL = LABELS.index("neutral")


class FusionHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 512, n_labels: int = 4, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_labels)
        )

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([img, txt, img * txt], dim=-1))


def train_head(
    img: np.ndarray,
    txt: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 30,
    lr: float = 1e-3,
    batch: int = 64,
    seed: int = SEED,
    hidden: int = 512,
) -> FusionHead:
    torch.manual_seed(seed)
    head = FusionHead(img.shape[1], hidden=hidden)
    counts = np.bincount(y, minlength=len(LABELS)).astype(np.float32)
    # Inverse-frequency weights for classes present; absent classes never occur in a batch.
    weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / len(LABELS), 1.0)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    ti, tt, ty = torch.tensor(img), torch.tensor(txt), torch.tensor(y, dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    head.train()
    for _ in range(epochs):
        order = torch.randperm(len(ty), generator=gen)
        for s in range(0, len(ty), batch):
            idx = order[s : s + batch]
            opt.zero_grad()
            loss_fn(head(ti[idx], tt[idx]), ty[idx]).backward()
            opt.step()
    head.eval()
    return head


def head_logits(head: FusionHead, img: np.ndarray, txt: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return head(torch.tensor(img), torch.tensor(txt)).numpy()


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def head_proba(
    head: FusionHead, img: np.ndarray, txt: np.ndarray, temperature: float = 1.0
) -> np.ndarray:
    return softmax(head_logits(head, img, txt) / temperature)


def fuse(
    text_p: np.ndarray, head_p: np.ndarray, has_text: np.ndarray, alpha: float | np.ndarray
) -> np.ndarray:
    """alpha·text + (1−alpha)·head; rows without any text use the head alone. alpha is one
    number or one per row."""
    a = np.where(has_text, alpha, 0.0)[:, None]
    return a * text_p + (1 - a) * head_p


def harm_score(p: np.ndarray) -> np.ndarray:
    return 1.0 - p[:, NEUTRAL]


def tune_alpha(text_p, head_p, has_text, y: np.ndarray) -> float:
    """Grid 0.0–1.0 (step 0.1) maximising AUROC; ties go to the alpha closest to 0.5."""
    harmful = (np.asarray(y) != NEUTRAL).astype(int)
    scored = []
    for alpha in np.round(np.linspace(0, 1, 11), 2):
        auc = roc_auc_score(harmful, harm_score(fuse(text_p, head_p, has_text, alpha)))
        scored.append((-round(auc, 9), abs(alpha - 0.5), float(alpha)))
    return min(scored)[2]


def proba_matrix(dicts: list[dict[str, float]]) -> np.ndarray:
    return np.array([[d[label] for label in LABELS] for d in dicts], dtype=np.float32)
