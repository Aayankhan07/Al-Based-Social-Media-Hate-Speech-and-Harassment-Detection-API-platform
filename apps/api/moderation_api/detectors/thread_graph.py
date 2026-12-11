"""Thread analysis for the v1 thread detector (docs/spec/06-thread-detector.md, steps 2-5, 7).

Pure functions over the messages and their per-message text-detector outputs: target
resolution, the directed abuse graph, pattern rules and the thread harassment score. No model
calls, so every rule is unit-tested with hand-made scores.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel

from moderation_api.detectors.base import DetectorOutput, ThreadMessage

Pattern = Literal["none", "single_incident", "repeated_targeting", "pile_on"]
MULTIPLIER: dict[str, float] = {
    "repeated_targeting": 1.0,
    "pile_on": 1.0,
    "single_incident": 0.7,
    "none": 0.3,
}
_MENTION = re.compile(r"@([\w.\-]+)")


class AuthorScore(BaseModel):
    author_id: str
    score: float  # noisy-OR of the author's non-neutral message weights
    message_ids: list[str]


class Edge(BaseModel):
    source: str
    target: str
    weight: float  # sum of per-message weights from source to target
    count: int  # n_ab: messages on this edge whose label is not neutral
    message_ids: list[str]  # those messages, in thread order


class ThreadResult(BaseModel):
    harassment_score: float
    pattern: Pattern
    targets: list[AuthorScore]
    offenders: list[AuthorScore]
    edges: list[Edge]


def message_weight(scores: dict[str, float]) -> float:
    return max(scores["harassment"], scores["hate"], 0.5 * scores["offensive"])


def noisy_or(weights: list[float]) -> float:
    p = 1.0
    for w in weights:
        p *= 1.0 - w
    return 1.0 - p


def resolve_targets(
    messages: list[ThreadMessage], display_names: dict[str, str]
) -> dict[str, str | None]:
    """Target author per message id: reply_to author, else @mention, else previous author."""
    by_id = {m.id: m for m in messages}
    # DECISION: author ids win over display names when a mention matches both.
    known = {k.lower(): v for k, v in display_names.items()}
    known.update({m.author_id.lower(): m.author_id for m in messages})
    out: dict[str, str | None] = {}
    for i, m in enumerate(messages):
        target: str | None = None
        if m.reply_to is not None and m.reply_to in by_id:
            target = by_id[m.reply_to].author_id
        else:
            for name in _MENTION.findall(m.text):
                cand = known.get(name.lower().rstrip(".-"))
                if cand is not None and cand != m.author_id:
                    target = cand
                    break
            if target is None:
                target = next(
                    (p.author_id for p in reversed(messages[:i]) if p.author_id != m.author_id),
                    None,
                )
        # DECISION: a reply to one's own message has no target (no self-edges).
        out[m.id] = None if target == m.author_id else target
    return out


def _minute(ts: str | None) -> str | None:
    if ts is None:
        return None
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M")


@dataclass
class _Acc:
    weights: list[float] = field(default_factory=list)
    flagged: list[tuple[ThreadMessage, float]] = field(default_factory=list)


def _repeated(acc: _Acc) -> bool:
    if len(acc.flagged) < 3:
        return False
    # DECISION: "mean message severity" = mean weight of the edge's non-neutral messages.
    if sum(w for _, w in acc.flagged) / len(acc.flagged) < 0.5:
        return False
    minutes = [_minute(m.timestamp) for m, _ in acc.flagged]
    if any(x is None for x in minutes):
        return True  # no timestamps: the time-spread rule does not apply
    return len(set(minutes)) >= 2


def _pattern(edges: dict[tuple[str, str], _Acc], outputs: list[DetectorOutput]) -> Pattern:
    # DECISION: repeated_targeting is checked first (spec order) when both patterns hold.
    if any(_repeated(a) for a in edges.values()):
        return "repeated_targeting"
    attackers: dict[str, set[str]] = defaultdict(set)
    for (a, b), acc in edges.items():
        if acc.flagged:
            attackers[b].add(a)
    if any(len(s) >= 3 for s in attackers.values()):
        return "pile_on"
    if any(o.label in ("hate", "harassment") for o in outputs):
        return "single_incident"
    return "none"


def _rank(
    edges: dict[tuple[str, str], _Acc], pos: dict[str, int], incoming: bool
) -> list[AuthorScore]:
    weights: dict[str, list[float]] = defaultdict(list)
    ids: dict[str, list[str]] = defaultdict(list)
    for (a, b), acc in edges.items():
        key = b if incoming else a
        for m, w in acc.flagged:
            weights[key].append(w)
            ids[key].append(m.id)
    order = sorted(weights, key=lambda k: (-sum(weights[k]), k))
    return [
        AuthorScore(
            author_id=k,
            score=round(noisy_or(weights[k]), 4),
            message_ids=sorted(ids[k], key=pos.__getitem__),
        )
        for k in order
    ]


def analyse_thread(
    messages: list[ThreadMessage],
    outputs: list[DetectorOutput],
    display_names: dict[str, str] | None = None,
) -> ThreadResult:
    if len(messages) != len(outputs):
        raise ValueError("analyse_thread needs one detector output per message")
    targets = resolve_targets(messages, display_names or {})
    pos = {m.id: i for i, m in enumerate(messages)}
    edges: dict[tuple[str, str], _Acc] = {}
    for m, out in zip(messages, outputs, strict=True):
        b = targets[m.id]
        if b is None:
            continue
        w = message_weight(out.scores)
        acc = edges.setdefault((m.author_id, b), _Acc())
        acc.weights.append(w)
        if out.label != "neutral":
            acc.flagged.append((m, w))
    pattern = _pattern(edges, outputs)
    raw = max((noisy_or(a.weights) for a in edges.values()), default=0.0)
    score = round(min(max(raw * MULTIPLIER[pattern], 0.0), 1.0), 4)
    return ThreadResult(
        harassment_score=score,
        pattern=pattern,
        targets=_rank(edges, pos, incoming=True),
        offenders=_rank(edges, pos, incoming=False),
        edges=[
            Edge(
                source=a,
                target=b,
                weight=round(sum(acc.weights), 4),
                count=len(acc.flagged),
                message_ids=[m.id for m, _ in acc.flagged],
            )
            for (a, b), acc in edges.items()
        ],
    )
