"""Reviewer agreement (spec 09): which items get a second review, and Cohen's kappa."""

import hashlib
from collections import Counter

SECOND_REVIEW_EVERY = 10


def selected_for_second_review(item_id: str) -> bool:
    # DECISION: "every 10th item" = sha256(id) mod 10 == 0: about 1 in 10, reproducible, and
    # independent of the order in which reviewers happen to work.
    return int(hashlib.sha256(item_id.encode()).hexdigest()[-8:], 16) % SECOND_REVIEW_EVERY == 0


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa between two raters' labels on the same items; None without items."""
    if len(a) != len(b):
        raise ValueError("label lists differ in length")
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)
