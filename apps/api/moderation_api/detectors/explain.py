import re
from collections.abc import Callable

import numpy as np

from moderation_api.detectors.base import Span

_WORD = re.compile(r"\S+")


def occlusion_spans(
    text: str,
    label: str,
    labels: list[str],
    run: Callable,
    max_words: int = 32,
    top_k: int = 10,
    mask_token: str = "<mask>",
) -> list[Span]:
    words = list(_WORD.finditer(text))[:max_words]
    if not words:
        return []
    li = labels.index(label)
    variants = [text[: m.start()] + mask_token + text[m.end() :] for m in words]
    probs, _ = run([text, *variants])
    base = probs[0][li]
    drops = np.clip(base - probs[1:, li], 0, None)
    if drops.max() <= 0:
        return []
    weights = drops / drops.max()
    order = np.argsort(-weights)[:top_k]
    return [
        Span(
            start=words[i].start(),
            end=words[i].end(),
            text=words[i].group(0),
            weight=float(weights[i]),
        )
        for i in order
        if weights[i] > 0
    ]
