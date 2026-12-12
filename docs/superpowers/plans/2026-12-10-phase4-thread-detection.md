# Phase 4 — Thread Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `POST /v1/moderate/thread`: the v1 rule-based thread detector (spec 06) that scores every message with the registered text detector, resolves who each message targets, builds a directed abuse graph, finds `repeated_targeting` / `pile_on` / `single_incident` / `none`, attributes offenders and targets. Also add a synthetic labelled-session generator and evaluation (session F1, offender attribution, latency per 50 messages), and a playground Thread tab with a graph view.

**Architecture:** `apps/api/moderation_api/detectors/thread_graph.py` holds the pure graph logic (no model calls). `detectors/thread.py` holds `ThreadV1Detector`, which wraps the registered text detector (batched `predict_batch`) and normalises and language-tags each message. The registry builds it when `THREAD_DETECTOR=v1|stub`. The router validates the request, runs the detector, applies the existing policy engine (`decide`) per message and to the thread, and logs one `requests` row with `endpoint="thread"`. `ml/moderation_ml/data/synth_threads.py` builds labelled sessions from the **test split** of the processed single-message datasets. `ml/moderation_ml/eval/evaluate_thread.py` runs the API's own `ThreadV1Detector` over them. The console gets `src/lib/thread.ts`, a `ThreadGraph` SVG component and a `ThreadPlayground` tab. No new model is trained.

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2, pytest; ml: pydantic, scikit-learn (`precision_recall_fscore_support`), the API package installed `--no-deps` in the ml env (already the case: `make ml-install`); Next.js console (Base UI tabs, Tailwind), Vitest, Playwright; k6.

## Global Constraints

- Labels `hate | offensive | harassment | neutral`. Thread detector `name = "thread"`. Every response carries `model_version`, which for threads is `f"thread-v1+{text_detector.version}"`.
- Request limits (spec 02): 2–200 messages (`MAX_THREAD_MESSAGES`, default 200; over the limit → `413 payload_too_large`). `id` unique. `reply_to` null or an `id` in the list. `author_id` is an opaque string. `language` in `auto|en|ur|ur-Latn` (else `422 unsupported_language`). Each message text ≤ `MAX_TEXT_CHARS` (10,000; else 413).
- Errors: 400 `validation_error`, 401, 413 `payload_too_large`, 422 `unsupported_language`, 503 `detector_unavailable`; all problem+json through the existing handlers.
- Algorithm constants (spec 06, verbatim). Message weight `max(scores.harassment, scores.hate, 0.5 * scores.offensive)`. `repeated_targeting`: an edge with `n_ab ≥ 3`, mean severity ≥ 0.5, ≥ 2 distinct minutes if timestamps exist. `pile_on`: ≥ 3 distinct authors with `n_ab ≥ 1` (label ≠ neutral) at one target. `single_incident`: any message labelled `hate` or `harassment` and no pattern. Score `max over edges of (1 − Π(1 − w_i))` × multiplier (`repeated_targeting` 1.0, `pile_on` 1.0, `single_incident` 0.7, `none` 0.3), clipped to [0, 1]. Session-level positive = `harassment_score ≥ 0.5`.
- No new model, no new heavy dependency. The thread detector reuses the registered text detector through `predict_batch` (batches of 32).
- Phase 2 (`normalize.py` with offset maps) and Phase 3 (review/governance) are used only through existing interfaces: `normalize(text) -> str`, `decide(label, scores, target_groups, normalized_text, *, sample_hit=False)`, `review_reason(decision, sampled)`, `record_request(...)`. If Phase 3 has changed any of these signatures by the time a task runs, call the new signature with the same meaning and say so in the commit message.
- Work on branch `phase4-thread`, created from `main` by the owner after Phase 2 (`phase2-robustness`) is merged. Do not build on an unmerged Phase 2/3 branch.
- Raw comments never enter git. Synthetic sessions are built from real dataset comments, so they live in `data/processed/threads/` (git-ignored). Only `ml/data/manifests/*.sha256` is committed. Failure files hold ids and numbers only, never text.
- Seed `20261205`. All tests run offline, with no GPU and no model artifact (stub text detector). `apps/api` coverage gate stays ≥ 85 % (`make test`).
- Do not invent datasets, metrics, numbers or URLs. The Instagram session dataset is obtained by the owner from its authors; until it exists, evaluation is synthetic-only and the report says so.
- Exit (spec 14): `/v1/moderate/thread` live; patterns and offender attribution tested on synthetic (and Instagram if obtained) sessions; session-level F1 ≥ 0.70 or documented failure analysis; p95 < 1.5 s for 50 messages; console playground thread tab with graph view.

## Decisions taken in this plan (spec changes land in the task that implements them)

1. **Thread-level label.** `harassment` if `harassment_score ≥ 0.5`, else `neutral`. `scores = {hate: 0, offensive: 0, harassment: s, neutral: 1 − s}`. Severity and action come from `decide()` with that label (spec 06 step 6 says "label harassment". Always passing `harassment` would flag a 0.01-score thread as `medium`/`flag`). Spec 06 note in Task 2.
2. **Threat wording anywhere in the thread counts.** The thread decision's `normalized_text` for `decide()` is all normalised messages joined by newlines (Task 4).
3. **Self-replies have no target**, so there are no self-edges. **Message order is the list order** (clients send chronologically). **Author ids win over display names** when an `@mention` matches both. Display names come from `context.display_names` (`{display name: author_id}`), which is a new optional request field (Tasks 1, 4, spec 02 note).
4. **"Mean message severity"** for `repeated_targeting` is the mean weight of the edge's non-neutral messages. The minutes rule is skipped when any of those messages has no timestamp. **`repeated_targeting` takes precedence over `pile_on`** when both hold (spec order) (Task 1).
5. **`targets` / `offenders`** list only authors with at least one non-neutral message on an incoming/outgoing edge. They are sorted by summed weight (spec), then `author_id`. `score` is the noisy-OR of those weights (bounded to [0, 1]). `message_ids` are those messages in thread order (Task 1).
6. **New optional `thread.edges`** in the response (`source, target, weight, count, message_ids`) feeds the console graph. Adding an optional field is not breaking (spec 02, Versioning) (Task 4).
7. **The response returns every message in input order.** Per-message `explanation` is the text detector's synchronous one. A deferred (`pending`) explanation is reported as `method: "skipped"`, because one request row holds one explanation (Task 2). Per-message `needs_review` equals whether the thread request was routed to review, because only the thread is queued (Task 4).
8. **`THREAD_DETECTOR=stub` is the same class as `v1`.** v1 has no artifact, and with `TEXT_DETECTOR=stub` it is deterministic (Task 3, spec 04 note). New setting `THREAD_DETECTOR_TIMEOUT_S` (default 15) (Task 3).
9. **The request row** uses `language_detected` = most common per-message language, `input_text` = JSON of the messages (spec 03), and `input_hash` = SHA-256 of that JSON. A thread counts as one request for rate limiting (Task 4).
10. **Synthetic sessions** come from the **test split** of the processed datasets (the `own` set from Phase 1 is not ready), with messages ≤ 280 characters. Positive label = `repeated_targeting` or `pile_on` (harassment only visible across the thread). `single_incident` and `none` are negatives. Each session uses one of three structures (`reply`, `mention`, `order`) so target resolution is measured too. File paths follow the package layout: `ml/moderation_ml/data/synth_threads.py`, `ml/moderation_ml/eval/evaluate_thread.py` (spec 06 note in Task 5).
11. **The Instagram loader is deferred.** `download.py` gets a manual entry. The loader is written once the authors' file is in hand and its columns are known (Task 5).

---

## File structure

```
apps/api/
  moderation_api/detectors/thread_graph.py   message_weight, noisy_or, resolve_targets, analyse_thread, ThreadResult/AuthorScore/Edge
  moderation_api/detectors/thread.py         ThreadV1Detector, MessageResult
  moderation_api/detectors/base.py           DetectorInput.context (modify)
  moderation_api/detectors/registry.py       THREAD_DETECTOR none|stub|v1 (modify)
  moderation_api/settings.py                 thread_detector_timeout_s (modify)
  moderation_api/schemas/moderate.py         Thread* request/response models (modify)
  moderation_api/routers/moderate.py         POST /v1/moderate/thread (modify)
  .env.example                               THREAD_DETECTOR_TIMEOUT_S (modify)
  tests/test_thread_graph.py test_thread_detector.py test_thread_registry.py test_thread_endpoint.py
ml/
  moderation_ml/data/synth_threads.py        SessionMessage, Session, Pools, build_pools, synth_session, synth_sessions, read/write, manifest, CLI
  moderation_ml/data/download.py             instagram_sessions manual entry (modify)
  moderation_ml/eval/evaluate_thread.py      build_detector, predict_session, compute_thread_metrics, failure_reason, latency_threads, measure_latency, CLI
  tests/test_synth_threads.py test_evaluate_thread.py test_download.py (modify)
apps/console/
  src/lib/types.ts (modify), src/lib/thread.ts, src/lib/thread.test.ts
  src/components/thread-graph.tsx, src/components/thread-playground.tsx
  src/app/playground/page.tsx (Thread tab), e2e/playground-thread.spec.ts, playwright.config.ts (THREAD_DETECTOR)
infra/k6/thread.js
docs/spec/02-api-contract.md, 04-detector-interface.md, 06-thread-detector.md, 11-infra-devops-observability.md, 14-roadmap-gates.md (notes / ticks)
docs/phase-reports/phase4.md
docs/superpowers/plans/README.md (status)
```

---

## Track A — Thread detector in the API

### Task 1: Thread graph analysis (pure functions)

**Files:**
- Create: `apps/api/moderation_api/detectors/thread_graph.py`, `apps/api/tests/test_thread_graph.py`

**Interfaces:**
- Consumes: `DetectorOutput`, `ThreadMessage` from `moderation_api/detectors/base.py`.
- Produces: `Pattern = Literal["none", "single_incident", "repeated_targeting", "pile_on"]`; `MULTIPLIER: dict[str, float]`; `message_weight(scores: dict[str, float]) -> float`; `noisy_or(weights: list[float]) -> float`; `resolve_targets(messages: list[ThreadMessage], display_names: dict[str, str]) -> dict[str, str | None]`; `analyse_thread(messages: list[ThreadMessage], outputs: list[DetectorOutput], display_names: dict[str, str] | None = None) -> ThreadResult`. Models: `AuthorScore(author_id: str, score: float, message_ids: list[str])`, `Edge(source: str, target: str, weight: float, count: int, message_ids: list[str])`, `ThreadResult(harassment_score: float, pattern: Pattern, targets: list[AuthorScore], offenders: list[AuthorScore], edges: list[Edge])`.

- [x] **Step 1: Write the failing test**

`apps/api/tests/test_thread_graph.py`:

```python
import pytest

from moderation_api.detectors.base import DetectorOutput, Explanation, ThreadMessage
from moderation_api.detectors.thread_graph import (
    analyse_thread,
    message_weight,
    noisy_or,
    resolve_targets,
)


def _out(label: str = "neutral", p: float = 0.97) -> DetectorOutput:
    if label == "neutral":
        scores = {"hate": 0.01, "offensive": 0.01, "harassment": 0.01, "neutral": 0.97}
    else:
        scores = {"hate": 0.0, "offensive": 0.0, "harassment": 0.0, "neutral": round(1 - p, 6)}
        scores[label] = p
    return DetectorOutput(
        label=label, scores=scores, explanation=Explanation(method="none"), model_version="t"
    )


def _m(i, author, text="hi", reply_to=None, minute=None) -> ThreadMessage:
    ts = None if minute is None else f"2026-12-05T09:{minute:02d}:00Z"
    return ThreadMessage(
        id=f"m{i}", author_id=author, text=text, reply_to=reply_to, timestamp=ts
    )


def test_message_weight_and_noisy_or():
    assert message_weight({"hate": 0.6, "offensive": 0.9, "harassment": 0.2, "neutral": 0}) == 0.6
    assert message_weight({"hate": 0.1, "offensive": 0.9, "harassment": 0.2, "neutral": 0}) == 0.45
    assert noisy_or([0.5, 0.5]) == pytest.approx(0.75)
    assert noisy_or([]) == 0.0


def test_resolve_targets_reply_mention_display_name_order_and_self():
    msgs = [
        _m(1, "u1"),
        _m(2, "u2", reply_to="m1"),
        _m(3, "u3", text="@U2 look"),
        _m(4, "u3", text="@ali see this"),
        _m(5, "u3", text="again"),
        _m(6, "u1", reply_to="m1"),
    ]
    assert resolve_targets(msgs, {"Ali": "u1"}) == {
        "m1": None,  # first message, nobody before it
        "m2": "u1",  # reply
        "m3": "u2",  # @mention of an author id, case-insensitive
        "m4": "u1",  # @mention of a display name
        "m5": "u2",  # previous message by a different author
        "m6": None,  # reply to own message: no self-edge
    }


def test_repeated_targeting():
    msgs = [_m(1, "u1")]
    msgs += [_m(i, "u2", reply_to="m1", minute=i) for i in (2, 3, 4)]
    msgs += [_m(5, "u3", reply_to="m1")]
    outs = [_out()] + [_out("harassment", 0.8)] * 3 + [_out()]
    r = analyse_thread(msgs, outs)
    assert r.pattern == "repeated_targeting"
    assert r.harassment_score == pytest.approx(0.992)
    assert [(a.author_id, a.message_ids) for a in r.offenders] == [("u2", ["m2", "m3", "m4"])]
    assert r.offenders[0].score == pytest.approx(0.992)
    assert [a.author_id for a in r.targets] == ["u1"]
    edge = next(e for e in r.edges if e.source == "u2")
    assert (edge.target, edge.count, edge.weight) == ("u1", 3, pytest.approx(2.4))


def test_repeated_within_one_minute_is_not_a_pattern():
    msgs = [_m(1, "u1")] + [_m(i, "u2", reply_to="m1", minute=1) for i in (2, 3, 4)]
    outs = [_out()] + [_out("harassment", 0.8)] * 3
    r = analyse_thread(msgs, outs)
    assert r.pattern == "single_incident"
    assert r.harassment_score == pytest.approx(0.992 * 0.7, abs=1e-4)


def test_repeated_without_timestamps_counts():
    msgs = [_m(1, "u1")] + [_m(i, "u2", reply_to="m1") for i in (2, 3, 4)]
    r = analyse_thread(msgs, [_out()] + [_out("harassment", 0.8)] * 3)
    assert r.pattern == "repeated_targeting"


def test_mild_repeated_messages_below_mean_severity():
    msgs = [_m(1, "u1")] + [_m(i, "u2", reply_to="m1") for i in (2, 3, 4)]
    r = analyse_thread(msgs, [_out()] + [_out("offensive", 0.8)] * 3)  # weight 0.4 each
    assert r.pattern == "none"
    assert r.harassment_score == pytest.approx((1 - 0.6**3) * 0.3, abs=1e-4)
    assert [a.author_id for a in r.offenders] == ["u2"]  # non-neutral, still attributed


def test_pile_on():
    msgs = [_m(1, "u1")] + [_m(i, f"u{i}", reply_to="m1") for i in (2, 3, 4)]
    r = analyse_thread(msgs, [_out()] + [_out("harassment", 0.7)] * 3)
    assert r.pattern == "pile_on"
    assert r.harassment_score == pytest.approx(0.7)
    assert [(a.author_id, a.message_ids) for a in r.targets] == [("u1", ["m2", "m3", "m4"])]
    assert r.targets[0].score == pytest.approx(1 - 0.3**3, abs=1e-4)
    assert [a.author_id for a in r.offenders] == ["u2", "u3", "u4"]


def test_single_incident_and_none():
    r = analyse_thread([_m(1, "u1"), _m(2, "u2", reply_to="m1")], [_out(), _out("hate", 0.9)])
    assert (r.pattern, r.harassment_score) == ("single_incident", pytest.approx(0.63))
    r = analyse_thread([_m(1, "u1"), _m(2, "u2", reply_to="m1")], [_out(), _out()])
    assert r.pattern == "none"
    assert r.harassment_score == pytest.approx(0.003)
    assert r.offenders == [] and r.targets == []
    assert [(e.source, e.target, e.count) for e in r.edges] == [("u2", "u1", 0)]


def test_one_output_per_message():
    with pytest.raises(ValueError):
        analyse_thread([_m(1, "u1"), _m(2, "u2")], [_out()])
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && pytest tests/test_thread_graph.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_api.detectors.thread_graph'`

- [x] **Step 3: Write minimal implementation**

`apps/api/moderation_api/detectors/thread_graph.py`:

```python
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
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd apps/api && pytest tests/test_thread_graph.py -v`
Expected: PASS (9 tests)

- [x] **Step 5: Lint and commit**

```bash
cd apps/api && ruff format . && ruff check . && cd ../..
git add apps/api/moderation_api/detectors/thread_graph.py apps/api/tests/test_thread_graph.py
git commit -m "feat(api): thread graph analysis (targets, abuse graph, patterns, score)"
```

### Task 2: `ThreadV1Detector`

**Files:**
- Create: `apps/api/moderation_api/detectors/thread.py`, `apps/api/tests/test_thread_detector.py`
- Modify: `apps/api/moderation_api/detectors/base.py` (`DetectorInput.context`), `docs/spec/04-detector-interface.md`, `docs/spec/06-thread-detector.md` (notes)

**Interfaces:**
- Consumes: `analyse_thread`, `ThreadResult` (Task 1); `normalize(text) -> str` from `moderation_api/normalize.py`; any `Detector` named `"text"`.
- Produces: `DetectorInput.context: dict | None = None`; `MessageResult(id: str, language: str, normalized_text: str, output: DetectorOutput)`; `ThreadV1Detector(text_detector: Detector, detect_language: Callable[[str], str], batch_size: int = 32)` with `name = "thread"`, `version = "thread-v1+<text version>"` after `load()`, `predict(inp) -> DetectorOutput` where `out.extra["thread"]` is a `ThreadResult` and `out.extra["messages"]` is a `list[MessageResult]` in input order. `context["display_names"]` (dict) is passed to `analyse_thread`.

- [x] **Step 1: Write the failing test**

`apps/api/tests/test_thread_detector.py`:

```python
import pytest

from moderation_api.detectors.base import (
    DetectorInput,
    DetectorOutput,
    Explanation,
    ThreadMessage,
)
from moderation_api.detectors.registry import DetectorRegistry
from moderation_api.detectors.stub import StubTextDetector
from moderation_api.detectors.thread import ThreadV1Detector
from moderation_api.langid import detect_language


class FakeText:
    name = "text"
    version = "text-fake"

    def __init__(self, method: str = "none") -> None:
        self.method = method
        self.batches: list[int] = []

    def load(self) -> None: ...

    def health(self) -> bool:
        return True

    def predict_batch(self, inps):
        self.batches.append(len(inps))
        return [
            DetectorOutput(
                label="harassment",
                scores={"hate": 0.0, "offensive": 0.0, "harassment": 0.9, "neutral": 0.1},
                explanation=Explanation(method=self.method, normalized_text=i.normalized_text),
                model_version=self.version,
                language=i.language,
            )
            for i in inps
        ]

    def predict(self, inp):
        return self.predict_batch([inp])[0]


def _det(text=None, **kw) -> ThreadV1Detector:
    t = text or StubTextDetector()
    t.load()
    d = ThreadV1Detector(t, detect_language, **kw)
    d.load()
    return d


def _msgs(*rows) -> list[ThreadMessage]:
    return [
        ThreadMessage(id=f"m{i}", author_id=a, text=t, reply_to=r)
        for i, (a, t, r) in enumerate(rows, start=1)
    ]


THREAD = _msgs(
    ("u1", "hello everyone", None),
    ("u2", "you stubharass", "m1"),
    ("u3", "nice weather", "m1"),
    ("u2", "stubharass again", "m1"),
    ("u2", "still stubharass", "m1"),
)


def test_version_and_health():
    d = _det()
    assert d.name == "thread"
    assert d.version == "thread-v1+text-stub-0.0.1"
    assert d.health()


def test_predict_scores_every_message_and_finds_the_pattern():
    out = _det().predict(DetectorInput(messages=THREAD))
    DetectorRegistry.validate_output(out)
    assert out.label == "harassment"
    assert out.model_version == "thread-v1+text-stub-0.0.1"
    res = out.extra["thread"]
    assert res.pattern == "repeated_targeting"
    assert res.offenders[0].author_id == "u2"
    msgs = out.extra["messages"]
    assert [m.id for m in msgs] == ["m1", "m2", "m3", "m4", "m5"]
    assert [m.output.label for m in msgs] == ["neutral", "harassment", "neutral"] + [
        "harassment"
    ] * 2
    assert msgs[0].language == "en"
    assert msgs[1].normalized_text == "you stubharass"


def test_neutral_thread_is_neutral():
    out = _det().predict(DetectorInput(messages=_msgs(("u1", "hi", None), ("u2", "hey", "m1"))))
    DetectorRegistry.validate_output(out)
    assert out.label == "neutral"
    assert out.scores["harassment"] < 0.5


def test_language_override_applies_to_every_message():
    out = _det().predict(DetectorInput(messages=THREAD, language="ur"))
    assert {m.language for m in out.extra["messages"]} == {"ur"}


def test_batches_and_pending_explanations():
    fake = FakeText(method="pending")
    out = _det(fake, batch_size=2).predict(DetectorInput(messages=THREAD))
    assert fake.batches == [2, 2, 1]
    assert {m.output.explanation.method for m in out.extra["messages"]} == {"skipped"}


def test_display_names_from_context():
    msgs = _msgs(("u1", "hello", None), ("u3", "hi", None), ("u2", "@Ali stubharass", None))
    out = _det().predict(
        DetectorInput(messages=msgs, context={"display_names": {"Ali": "u1"}})
    )
    edges = {(e.source, e.target) for e in out.extra["thread"].edges}
    assert ("u2", "u1") in edges


def test_needs_two_messages():
    with pytest.raises(ValueError):
        _det().predict(DetectorInput(messages=THREAD[:1]))


def test_predict_batch():
    outs = _det().predict_batch([DetectorInput(messages=THREAD)] * 2)
    assert [o.label for o in outs] == ["harassment", "harassment"]
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && pytest tests/test_thread_detector.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_api.detectors.thread'`

- [x] **Step 3: Write minimal implementation**

In `apps/api/moderation_api/detectors/base.py`, add one field to `DetectorInput` after `messages`:

```python
    messages: list[ThreadMessage] | None = None
    context: dict | None = None  # thread detector: {"display_names": {name: author_id}}
```

`apps/api/moderation_api/detectors/thread.py`:

```python
"""v1 thread detector (docs/spec/06-thread-detector.md): the registered text detector scores
every message, then thread_graph turns the scores into a thread decision. No model of its own.
"""

from collections.abc import Callable

from pydantic import BaseModel

from moderation_api.detectors.base import (
    Detector,
    DetectorInput,
    DetectorOutput,
    Explanation,
)
from moderation_api.detectors.thread_graph import analyse_thread
from moderation_api.normalize import normalize


class MessageResult(BaseModel):
    id: str
    language: str
    normalized_text: str
    output: DetectorOutput


def _settled(out: DetectorOutput) -> DetectorOutput:
    """DECISION: deferred explanations are not computed for thread messages (one request row
    holds one explanation); they are reported as method "skipped"."""
    if out.explanation.method != "pending":
        return out
    expl = Explanation(method="skipped", normalized_text=out.explanation.normalized_text)
    return out.model_copy(update={"explanation": expl})


class ThreadV1Detector:
    name = "thread"

    def __init__(
        self,
        text_detector: Detector,
        detect_language: Callable[[str], str],
        batch_size: int = 32,
    ) -> None:
        self.text = text_detector
        self.detect_language = detect_language
        self.batch_size = batch_size
        self.version = ""
        self._loaded = False

    def load(self) -> None:
        self.version = f"thread-v1+{self.text.version}"
        self._loaded = True

    def health(self) -> bool:
        return self._loaded and self.text.health()

    def predict(self, inp: DetectorInput) -> DetectorOutput:
        msgs = inp.messages or []
        if len(msgs) < 2:
            raise ValueError("a thread needs at least 2 messages")
        inps: list[DetectorInput] = []
        for m in msgs:
            norm = normalize(m.text)
            lang = inp.language or self.detect_language(norm)
            inps.append(DetectorInput(text=m.text, normalized_text=norm, language=lang))
        outs: list[DetectorOutput] = []
        for i in range(0, len(inps), self.batch_size):
            outs.extend(self.text.predict_batch(inps[i : i + self.batch_size]))
        outs = [_settled(o) for o in outs]
        names = (inp.context or {}).get("display_names") or {}
        result = analyse_thread(msgs, outs, names)
        s = result.harassment_score
        return DetectorOutput(
            # DECISION (spec 06 note): thread label is harassment only when the score is >= 0.5.
            label="harassment" if s >= 0.5 else "neutral",
            scores={"hate": 0.0, "offensive": 0.0, "harassment": s, "neutral": 1.0 - s},
            explanation=Explanation(method="thread"),
            model_version=self.version,
            language=inp.language,
            extra={
                "thread": result,
                "messages": [
                    MessageResult(
                        id=m.id,
                        language=i.language or "en",
                        normalized_text=i.normalized_text or "",
                        output=o,
                    )
                    for m, i, o in zip(msgs, inps, outs, strict=True)
                ],
            },
        )

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        return [self.predict(i) for i in inps]
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd apps/api && pytest tests/test_thread_detector.py tests/test_detectors.py -v`
Expected: PASS (all; `test_detectors.py` is unchanged and still passes with the new optional field)

- [x] **Step 5: Spec notes**

In `docs/spec/04-detector-interface.md`, under the `DetectorInput` code block, add:

```markdown
<!-- added during Phase 4 --> `DetectorInput.context: dict | None` carries request context to the thread detector (`{"display_names": {name: author_id}}` for @mention resolution). Text and image detectors ignore it.
```

In `docs/spec/06-thread-detector.md`, at the end of "Algorithm (v1, no new training)", add:

```markdown
<!-- added during Phase 4 --> Implementation details (`apps/api/moderation_api/detectors/thread_graph.py`, `thread.py`):
- Message order is the list order. A reply to one's own message has no target (no self-edges). When an @mention matches both an author id and a display name, the author id wins.
- "Mean message severity" is the mean weight of the edge's non-neutral messages. The minutes rule is skipped when any of them has no timestamp. `repeated_targeting` is checked before `pile_on`.
- `targets`/`offenders` list only authors with ≥ 1 non-neutral message on an incoming/outgoing edge. `score` is the noisy-OR of those message weights. `message_ids` are those messages in thread order.
- Step 6: the thread label is `harassment` when the score is ≥ 0.5, else `neutral` (`scores.harassment = score`, `scores.neutral = 1 − score`), and that label goes through the policy engine. Always passing `harassment` would flag a near-zero thread as `medium`/`flag`.
- Per-message explanations are the text detector's synchronous ones; a deferred (`pending`) explanation is reported as `skipped`.
```

- [x] **Step 6: Lint and commit**

```bash
cd apps/api && ruff format . && ruff check . && cd ../..
git add apps/api/moderation_api/detectors/base.py apps/api/moderation_api/detectors/thread.py apps/api/tests/test_thread_detector.py docs/spec/04-detector-interface.md docs/spec/06-thread-detector.md
git commit -m "feat(api): ThreadV1Detector over the registered text detector"
```

### Task 3: Registry wiring and settings

**Files:**
- Create: `apps/api/tests/test_thread_registry.py`
- Modify: `apps/api/moderation_api/detectors/registry.py`, `apps/api/moderation_api/settings.py`, `apps/api/.env.example`, `docs/spec/04-detector-interface.md`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Consumes: `ThreadV1Detector` (Task 2); `build_langid(settings).detect` from `moderation_api/langid.py`.
- Produces: `Settings.thread_detector_timeout_s: float = 15.0`; `THREAD_DETECTOR` values `none` (default) / `stub` / `v1`; `registry.get("thread")` / `registry.has("thread")`; `/health` reports `"thread": "ok"` when enabled.

- [x] **Step 1: Write the failing test**

`apps/api/tests/test_thread_registry.py`:

```python
import pytest

from moderation_api.detectors.base import DetectorInput, ThreadMessage
from moderation_api.detectors.registry import DetectorRegistry
from moderation_api.settings import Settings


def _reg(**kw) -> DetectorRegistry:
    reg = DetectorRegistry(Settings(_env_file=None, text_detector="stub", **kw))
    reg.load_all()
    return reg


@pytest.mark.parametrize("kind", ["v1", "stub"])
def test_thread_detector_registered(kind):
    reg = _reg(thread_detector=kind)
    assert reg.health()["thread"] == "ok"
    assert reg.get("thread").version == "thread-v1+text-stub-0.0.1"


def test_thread_detector_off_by_default():
    assert _reg().health()["thread"] == "missing"


def test_unknown_thread_detector():
    with pytest.raises(ValueError, match="THREAD_DETECTOR"):
        _reg(thread_detector="gru")


def test_thread_timeout_default():
    assert Settings(_env_file=None).thread_detector_timeout_s == 15.0


def test_registry_run_validates_thread_output():
    reg = _reg(thread_detector="v1")
    msgs = [
        ThreadMessage(id="m1", author_id="u1", text="hi"),
        ThreadMessage(id="m2", author_id="u2", text="you stubharass", reply_to="m1"),
    ]
    out = reg.run("thread", DetectorInput(messages=msgs), 5.0)
    assert out.label == "harassment"  # single_incident: 0.9 * 0.7 = 0.63
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && pytest tests/test_thread_registry.py -v`
Expected: FAIL. `health()["thread"] == "missing"` for `v1`/`stub`, no `ValueError` for `gru`, and `AttributeError: 'Settings' object has no attribute 'thread_detector_timeout_s'`.

- [x] **Step 3: Write minimal implementation**

`apps/api/moderation_api/settings.py`: after `image_detector_timeout_s: float = 15.0`, add:

```python
    thread_detector_timeout_s: float = 15.0
```

`apps/api/moderation_api/detectors/registry.py`: replace the line `# the thread detector is registered in Phase 4.` with:

```python
        if s.thread_detector in ("v1", "stub"):
            # DECISION: v1 has no artifact of its own, so "stub" (spec 04) is the same rules;
            # with TEXT_DETECTOR=stub it is fully deterministic.
            from moderation_api.detectors.thread import ThreadV1Detector
            from moderation_api.langid import build_langid

            thr: Detector = ThreadV1Detector(self._detectors["text"], build_langid(s).detect)
            thr.load()
            self._detectors["thread"] = thr
        elif s.thread_detector != "none":
            raise ValueError(f"unknown THREAD_DETECTOR={s.thread_detector!r}")
```

`apps/api/.env.example`: after `THREAD_DETECTOR=none`, add `THREAD_DETECTOR_TIMEOUT_S=15`.

- [x] **Step 4: Run test to verify it passes**

Run: `cd apps/api && pytest tests/test_thread_registry.py tests/test_detectors.py tests/test_health.py -v`
Expected: PASS

- [x] **Step 5: Spec notes**

In `docs/spec/04-detector-interface.md`, under the configuration table, add:

```markdown
<!-- added during Phase 4 --> `THREAD_DETECTOR=stub` and `v1` build the same `ThreadV1Detector` (it has no artifact; with `TEXT_DETECTOR=stub` it is deterministic). Its timeout is `THREAD_DETECTOR_TIMEOUT_S` (default 15 s), because it runs the text detector on up to 200 messages.
```

In `docs/spec/11-infra-devops-observability.md`, change the `THREAD_DETECTOR` row to:

```markdown
| `THREAD_DETECTOR` / `THREAD_DETECTOR_TIMEOUT_S` | `none` / `15` | `none`, `stub`, `v1` <!-- changed during Phase 4 --> |
```

- [x] **Step 6: Lint and commit**

```bash
cd apps/api && ruff format . && ruff check . && cd ../..
git add apps/api/moderation_api/detectors/registry.py apps/api/moderation_api/settings.py apps/api/.env.example apps/api/tests/test_thread_registry.py docs/spec/04-detector-interface.md docs/spec/11-infra-devops-observability.md
git commit -m "feat(api): register the thread detector (THREAD_DETECTOR=v1|stub)"
```

### Task 4: `POST /v1/moderate/thread`

**Files:**
- Create: `apps/api/tests/test_thread_endpoint.py`
- Modify: `apps/api/moderation_api/schemas/moderate.py`, `apps/api/moderation_api/routers/moderate.py`, `docs/spec/02-api-contract.md`

**Interfaces:**
- Consumes: `registry.run("thread", inp, settings.thread_detector_timeout_s)`; `out.extra["thread"]: ThreadResult`, `out.extra["messages"]: list[MessageResult]` (Task 2); `decide`, `sample_hit`, `review_reason`, `record_request` (existing).
- Produces: request `ThreadModerationRequest(messages: list[ThreadMessageIn] (min 2), language: str = "auto", context: dict | None)`, where `ThreadMessageIn(id, author_id, text (min 1), reply_to: str | None, timestamp: str | None (ISO-8601))`. Response `ThreadModerationResponse(request_id, model_version, messages: list[ThreadMessageResult(id, language_detected, decision: Decision, explanation: ExplanationOut)], thread: ThreadSummary(harassment_score, severity, recommended_action, targets: list[ThreadAuthorOut(author_id, score, message_ids)], offenders, pattern, edges: list[ThreadEdgeOut(source, target, weight, count, message_ids)]), latency_ms, created_at)`. The console (Task 8) mirrors these names.

- [x] **Step 1: Write the failing test**

`apps/api/tests/test_thread_endpoint.py`:

```python
import json

import pytest

from moderation_api.db.models import RequestRecord, ReviewItem


@pytest.fixture
def settings(settings):
    settings.thread_detector = "v1"
    return settings


def _msgs(*rows):
    return [
        {"id": f"m{i}", "author_id": a, "text": t, "reply_to": r, "timestamp": ts}
        for i, (a, t, r, ts) in enumerate(rows, start=1)
    ]


BULLY = _msgs(
    ("u1", "hello all", None, "2026-12-05T09:00:00Z"),
    ("u2", "you stubharass", "m1", "2026-12-05T09:01:00Z"),
    ("u2", "you stubharass", "m1", "2026-12-05T09:02:00Z"),
    ("u2", "you stubharass", "m1", "2026-12-05T09:03:00Z"),
    ("u3", "nice weather", "m1", None),
)
CALM = _msgs(("u1", "hello", None, None), ("u2", "hi there", "m1", None))


def _post(client, auth, messages, **extra):
    return client.post(
        "/v1/moderate/thread", json={"messages": messages, **extra}, headers=auth
    )


def test_repeated_targeting_thread(client, auth, db):
    r = _post(client, auth, BULLY)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_version"] == "thread-v1+text-stub-0.0.1"
    t = body["thread"]
    assert t["pattern"] == "repeated_targeting"
    assert t["harassment_score"] >= 0.5
    assert (t["severity"], t["recommended_action"]) == ("high", "limit")
    assert t["offenders"][0] == {
        "author_id": "u2",
        "score": pytest.approx(0.999),
        "message_ids": ["m2", "m3", "m4"],
    }
    assert t["targets"][0]["author_id"] == "u1"
    assert {"source": "u2", "target": "u1"}.items() <= t["edges"][0].items()
    assert [m["id"] for m in body["messages"]] == ["m1", "m2", "m3", "m4", "m5"]
    assert body["messages"][1]["decision"]["label"] == "harassment"
    assert body["messages"][1]["language_detected"] == "en"
    row = db.get(RequestRecord, body["request_id"])
    assert (row.endpoint, row.label, row.language_detected) == ("thread", "harassment", "en")
    assert len(json.loads(row.input_text)) == 5
    assert row.explanation["method"] == "thread"


def test_calm_thread(client, auth):
    t = _post(client, auth, CALM).json()["thread"]
    assert t["pattern"] == "none"
    assert t["harassment_score"] < 0.5
    assert (t["severity"], t["recommended_action"]) == ("none", "allow")
    assert t["offenders"] == [] and t["targets"] == []


def test_display_names_resolve_mentions(client, auth):
    msgs = _msgs(
        ("u1", "hello", None, None), ("u3", "hi", None, None), ("u2", "@Ali stubharass", None, None)
    )
    r = _post(client, auth, msgs, context={"display_names": {"Ali": "u1"}})
    edges = {(e["source"], e["target"]) for e in r.json()["thread"]["edges"]}
    assert ("u2", "u1") in edges


def test_routed_thread_marks_every_message(client, auth, db, settings):
    settings.review_sample_rate = 1.0
    body = _post(client, auth, CALM).json()
    assert all(m["decision"]["needs_review"] for m in body["messages"])
    assert db.query(ReviewItem).filter_by(request_id=body["request_id"]).count() == 1


def test_errors(client, auth, settings):
    assert _post(client, auth, CALM[:1]).status_code == 400
    dup = [CALM[0], {**CALM[1], "id": "m1"}]
    assert _post(client, auth, dup).status_code == 400
    bad_reply = [CALM[0], {**CALM[1], "reply_to": "m9"}]
    assert _post(client, auth, bad_reply).status_code == 400
    bad_ts = [CALM[0], {**CALM[1], "timestamp": "yesterday"}]
    assert _post(client, auth, bad_ts).status_code == 400
    r = _post(client, auth, CALM, context={"display_names": ["u1"]})
    assert r.status_code == 400
    assert _post(client, auth, CALM, language="fr").status_code == 422
    assert client.post("/v1/moderate/thread", json={"messages": CALM}).status_code == 401
    settings.max_text_chars = 3
    assert _post(client, auth, CALM).status_code == 413
    settings.max_text_chars = 10000
    settings.max_thread_messages = 3
    r = _post(client, auth, BULLY[:4])
    assert r.status_code == 413
    assert r.json()["type"].endswith("payload_too_large")


def test_detector_missing_is_503(client, auth, app):
    app.state.registry._detectors.pop("thread")
    r = _post(client, auth, CALM)
    assert r.status_code == 503
    assert r.json()["type"].endswith("detector_unavailable")


def test_health_reports_thread(client):
    assert client.get("/health").json()["detectors"]["thread"] == "ok"
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && pytest tests/test_thread_endpoint.py -v`
Expected: FAIL. `POST /v1/moderate/thread` returns 404 (`assert 404 == 200`). `test_health_reports_thread` passes already.

- [x] **Step 3: Write minimal implementation**

`apps/api/moderation_api/schemas/moderate.py`: change the imports and append the thread models:

```python
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from moderation_api.policy import Action, Severity
from moderation_api.schemas.common import Decision, ExplanationOut
```

```python
class ThreadMessageIn(BaseModel):
    id: str = Field(min_length=1)
    author_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    reply_to: str | None = None
    timestamp: str | None = None

    @field_validator("timestamp")
    @classmethod
    def _iso(cls, v: str | None) -> str | None:
        if v is not None:
            datetime.fromisoformat(v)  # ValueError -> 400 validation_error
        return v


class ThreadModerationRequest(BaseModel):
    # The upper bound (MAX_THREAD_MESSAGES) is checked in the router: it is a 413, not a 400.
    messages: list[ThreadMessageIn] = Field(min_length=2)
    language: str = "auto"
    context: dict | None = None


class ThreadMessageResult(BaseModel):
    id: str
    language_detected: str
    decision: Decision
    explanation: ExplanationOut


class ThreadAuthorOut(BaseModel):
    author_id: str
    score: float
    message_ids: list[str]


class ThreadEdgeOut(BaseModel):
    source: str
    target: str
    weight: float
    count: int
    message_ids: list[str]


class ThreadSummary(BaseModel):
    harassment_score: float
    severity: Severity
    recommended_action: Action
    targets: list[ThreadAuthorOut]
    offenders: list[ThreadAuthorOut]
    pattern: Literal["none", "single_incident", "repeated_targeting", "pile_on"]
    edges: list[ThreadEdgeOut] = Field(default_factory=list)


class ThreadModerationResponse(BaseModel):
    request_id: str
    model_version: str
    messages: list[ThreadMessageResult]
    thread: ThreadSummary
    latency_ms: int
    created_at: str
```

`apps/api/moderation_api/routers/moderate.py`: extend the imports:

```python
import json
from collections import Counter
```

```python
from moderation_api.detectors.base import DetectorInput, ThreadMessage
```

```python
from moderation_api.schemas.moderate import (
    LANGUAGES,
    ImageModerationJson,
    ImageModerationResponse,
    TextModerationRequest,
    TextModerationResponse,
    ThreadAuthorOut,
    ThreadEdgeOut,
    ThreadMessageResult,
    ThreadModerationRequest,
    ThreadModerationResponse,
    ThreadSummary,
)
```

and append at the end of the file:

```python
def _validate_thread(body: ThreadModerationRequest, settings) -> None:
    if len(body.messages) > settings.max_thread_messages:
        raise ApiError(
            413, "payload_too_large", f"thread exceeds {settings.max_thread_messages} messages"
        )
    if any(len(m.text) > settings.max_text_chars for m in body.messages):
        raise ApiError(
            413, "payload_too_large", f"a message exceeds {settings.max_text_chars} characters"
        )
    if body.language not in LANGUAGES:
        raise ApiError(422, "unsupported_language", "language must be one of auto, en, ur, ur-Latn")
    ids = [m.id for m in body.messages]
    if len(set(ids)) != len(ids):
        raise ApiError(400, "validation_error", "message ids must be unique")
    known = set(ids)
    if any(m.reply_to is not None and m.reply_to not in known for m in body.messages):
        raise ApiError(
            400, "validation_error", "reply_to must be the id of a message in the thread"
        )
    names = (body.context or {}).get("display_names")
    if names is not None and not (
        isinstance(names, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in names.items())
    ):
        raise ApiError(
            400, "validation_error", "context.display_names must map display names to author ids"
        )


def _message_result(p, routed: bool) -> ThreadMessageResult:
    o = p.output
    pol = decide(o.label, o.scores, o.target_groups, p.normalized_text)
    # DECISION: needs_review means "this request was routed to review"; only the thread is queued.
    decision = Decision(
        label=o.label,
        scores=o.scores,
        confidence=o.scores[o.label],
        target_groups=o.target_groups,
        **{**pol.model_dump(), "needs_review": routed},
    )
    return ThreadMessageResult(
        id=p.id,
        language_detected=p.language,
        decision=decision,
        explanation=ExplanationOut(**o.explanation.model_dump()),
    )


@router.post("/moderate/thread", response_model=ThreadModerationResponse)
def moderate_thread(
    body: ThreadModerationRequest,
    request: Request,
    key: ApiKeyContext = Depends(rate_limit),
    db: Session = Depends(get_db),
) -> ThreadModerationResponse:
    settings = request.app.state.settings
    registry = request.app.state.registry
    t0 = perf_counter()
    request_id = request.state.request_id
    _validate_thread(body, settings)
    if not registry.has("thread"):
        raise ApiError(503, "detector_unavailable", "thread detector is not enabled")

    inp = DetectorInput(
        messages=[ThreadMessage(**m.model_dump()) for m in body.messages],
        language=None if body.language == "auto" else body.language,
        context=body.context,
    )
    out = registry.run("thread", inp, settings.thread_detector_timeout_s)
    result = out.extra["thread"]
    per = out.extra["messages"]
    sampled = sample_hit(request_id, settings.review_sample_rate)
    # DECISION: threat wording anywhere in the thread counts for the thread decision.
    joined = "\n".join(p.normalized_text for p in per)
    pol = decide(out.label, out.scores, [], joined, sample_hit=sampled)
    decision = Decision(
        label=out.label,
        scores=out.scores,
        confidence=out.scores[out.label],
        target_groups=[],
        **pol.model_dump(),
    )
    reason = review_reason(decision, sampled)
    messages = [_message_result(p, routed=reason is not None) for p in per]
    lang = Counter(p.language for p in per).most_common(1)[0][0]
    latency_ms = int((perf_counter() - t0) * 1000)
    record_request(
        db,
        request_id=request_id,
        key=key,
        endpoint="thread",
        language_requested=body.language,
        language_detected=lang,
        out=out,
        decision=decision,
        input_text=json.dumps([m.model_dump() for m in body.messages], ensure_ascii=False),
        context=body.context,
        latency_ms=latency_ms,
        reason=reason,
    )
    return ThreadModerationResponse(
        request_id=request_id,
        model_version=out.model_version,
        messages=messages,
        thread=ThreadSummary(
            harassment_score=result.harassment_score,
            severity=decision.severity,
            recommended_action=decision.recommended_action,
            targets=[ThreadAuthorOut(**a.model_dump()) for a in result.targets],
            offenders=[ThreadAuthorOut(**a.model_dump()) for a in result.offenders],
            pattern=result.pattern,
            edges=[ThreadEdgeOut(**e.model_dump()) for e in result.edges],
        ),
        latency_ms=latency_ms,
        created_at=_now_iso(),
    )
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd apps/api && pytest tests/test_thread_endpoint.py -v && cd ../.. && make test`
Expected: PASS. `make test` stays at coverage ≥ 85 %.

- [x] **Step 5: Spec notes**

In `docs/spec/02-api-contract.md`, under the `POST /v1/moderate/thread` section (after the `pattern` line), add:

```markdown
<!-- added during Phase 4 -->
- Optional request field `context` (object, echoed into the request log). `context.display_names` maps display names to `author_id`s so `@name` mentions resolve to authors (`06-thread-detector.md`, step 2). It must be an object of strings (else 400).
- 400 `validation_error`: fewer than 2 messages, duplicate `id`, `reply_to` not in the list, `timestamp` not ISO-8601, empty `text`. 413 `payload_too_large`: more than `MAX_THREAD_MESSAGES` (200) messages, or a message over 10,000 characters.
- `messages` returns every input message, in input order. Per-message `explanation` is the text detector's synchronous explanation; deferred explanations are not computed for threads and come back as `method: "skipped"`. Per-message `decision.needs_review` equals whether the thread request was routed to review (only the thread is queued).
- `thread.edges` (optional): `[{source, target, weight, count, message_ids}]`, the directed abuse graph (weight = sum of message weights, count = non-neutral messages). The console draws it.
- `thread.severity` / `recommended_action` come from the policy engine with label `harassment` when `harassment_score ≥ 0.5`, else `neutral`. Threat wording in any message counts.
- A thread request counts as one request for rate limiting and usage.
```

- [x] **Step 6: Lint and commit**

```bash
cd apps/api && ruff format . && ruff check . && cd ../..
git add apps/api/moderation_api/schemas/moderate.py apps/api/moderation_api/routers/moderate.py apps/api/tests/test_thread_endpoint.py docs/spec/02-api-contract.md
git commit -m "feat(api): POST /v1/moderate/thread"
```

## Track B — Synthetic sessions and evaluation

### Task 5: Session schema and synthetic session generator (+ Instagram manual entry)

**Files:**
- Create: `ml/moderation_ml/data/synth_threads.py`, `ml/tests/test_synth_threads.py`
- Modify: `ml/moderation_ml/data/download.py`, `ml/tests/test_download.py`, `docs/spec/06-thread-detector.md` (note)

**Interfaces:**
- Consumes: `Record`, `read_jsonl` from `moderation_ml/schema.py`.
- Produces: `PATTERNS`, `STRUCTURES`, `POSITIVE`, `SEED = 20261205`, `MAX_CHARS = 280`; `SessionMessage(id, author_id, text, reply_to, timestamp, source_label)`; `Session(id, dataset, language, pattern, structure, label: int, target: str | None, offenders: list[str], messages: list[SessionMessage])`; `Pools(neutral, abusive, mild)` (dataclass of `list[tuple[str, str]]` = (text, label)); `build_pools(records, split="test", language=None) -> Pools`; `synth_session(rng, pools, pattern, structure, sid, n_messages, language, dataset="synthetic") -> Session`; `synth_sessions(pools, n, seed=SEED, language="en", min_messages=6, max_messages=30, dataset="synthetic") -> list[Session]`; `read_sessions(path)`, `write_sessions(path, sessions)`, `write_session_manifest(path, sessions) -> str`; CLI `python -m moderation_ml.data.synth_threads`.

- [x] **Step 1: Write the failing test**

`ml/tests/test_synth_threads.py`:

```python
import random
from collections import Counter

import pytest

from moderation_ml.data.synth_threads import (
    PATTERNS,
    build_pools,
    read_sessions,
    synth_session,
    synth_sessions,
    write_session_manifest,
    write_sessions,
)
from moderation_ml.schema import Record


def _rec(i, label, text, split="test", language="en", uncertain=False):
    return Record(
        id=f"r{i}",
        dataset="d",
        text=text,
        language=language,
        label=label,
        split=split,
        uncertain=uncertain,
    )


RECS = [
    _rec(1, "neutral", "hello there"),
    _rec(2, "neutral", "nice game"),
    _rec(3, "harassment", "you stubharass"),
    _rec(4, "hate", "stubhate them"),
    _rec(5, "offensive", "stuboffend lol"),
    _rec(6, "neutral", "train only", split="train"),
    _rec(7, "neutral", "x" * 300),
    _rec(8, "neutral", "unsure", uncertain=True),
    _rec(9, "neutral", "urdu text", language="ur"),
]
POOLS = build_pools(RECS, language="en")


def _attacks(s):
    return [m for m in s.messages if m.source_label != "neutral"]


def test_build_pools_filters_split_length_uncertain_language():
    assert sorted(t for t, _ in POOLS.neutral) == ["hello there", "nice game"]
    assert sorted(lbl for _, lbl in POOLS.abusive) == ["harassment", "hate"]
    assert POOLS.mild == [("stuboffend lol", "offensive")]
    with pytest.raises(ValueError, match="abusive"):
        build_pools(RECS, language="ur")


def test_repeated_targeting_reply():
    s = synth_session(random.Random(1), POOLS, "repeated_targeting", "reply", "s1", 12, "en")
    att = _attacks(s)
    assert s.label == 1 and len(s.offenders) == 1
    assert s.target == s.messages[0].author_id
    assert len(att) >= 3 and {m.author_id for m in att} == set(s.offenders)
    by_id = {m.id: m for m in s.messages}
    assert all(by_id[m.reply_to].author_id == s.target for m in att)
    stamps = [m.timestamp for m in s.messages]
    assert stamps == sorted(stamps)
    assert len({t[:16] for t in stamps}) == len(stamps)  # every message in its own minute


def test_pile_on_mention():
    s = synth_session(random.Random(2), POOLS, "pile_on", "mention", "s2", 10, "en")
    att = _attacks(s)
    assert s.label == 1 and len(s.offenders) >= 3
    assert sorted(m.author_id for m in att) == sorted(s.offenders)
    assert all(m.text.startswith(f"@{s.target} ") for m in att)
    assert all(m.reply_to is None for m in s.messages)


def test_none_and_single_incident_order():
    n = synth_session(random.Random(3), POOLS, "none", "order", "s3", 8, "en")
    assert n.label == 0 and n.offenders == [] and n.target is None and not _attacks(n)
    one = synth_session(random.Random(4), POOLS, "single_incident", "order", "s4", 8, "en")
    assert one.label == 0 and len(_attacks(one)) == 1
    assert _attacks(one)[0].source_label in ("hate", "harassment")
    assert all(m.reply_to is None for m in one.messages)


def test_synth_sessions_balanced_deterministic_roundtrip(tmp_path):
    a = synth_sessions(POOLS, 24, seed=7, language="en")
    assert a == synth_sessions(POOLS, 24, seed=7, language="en")
    assert Counter(s.pattern for s in a) == {p: 6 for p in PATTERNS}
    assert Counter(s.structure for s in a) == {"reply": 8, "mention": 8, "order": 8}
    assert all(6 <= len(s.messages) <= 30 for s in a)
    assert len({s.id for s in a}) == 24
    write_sessions(tmp_path / "s.jsonl", a)
    assert read_sessions(tmp_path / "s.jsonl") == a
    h = write_session_manifest(tmp_path / "m.sha256", a)
    a[0].label = 1 - a[0].label
    assert write_session_manifest(tmp_path / "m2.sha256", a) != h
```

Append to `ml/tests/test_download.py`:

```python
def test_instagram_sessions_is_a_manual_step(tmp_path):
    import pytest

    with pytest.raises(SystemExit, match="dataset authors"):
        download("instagram_sessions", tmp_path)
```

and add `"instagram_sessions",` to the set in `test_sources_known`.

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && pytest tests/test_synth_threads.py tests/test_download.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.data.synth_threads'`, `KeyError: 'instagram_sessions'`, and the `test_sources_known` set mismatch.

- [x] **Step 3: Write minimal implementation**

`ml/moderation_ml/data/synth_threads.py`:

```python
"""Synthetic labelled conversation threads (docs/spec/06-thread-detector.md, Evaluation).

Built from labelled single messages, so each session has a known pattern, offenders and
target. That lets us measure the thread detector's pattern rules and offender attribution
without a session dataset. Messages come from the *test* split of the processed datasets, so
no session text was seen in training. Generated files hold real comments: they live under
data/ only (git-ignored); only the manifest is committed.
"""

import argparse
import hashlib
import random
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from moderation_ml.schema import Label, Record, read_jsonl

Pattern = Literal["none", "single_incident", "repeated_targeting", "pile_on"]
Structure = Literal["reply", "mention", "order"]
PATTERNS: tuple[Pattern, ...] = ("none", "single_incident", "repeated_targeting", "pile_on")
STRUCTURES: tuple[Structure, ...] = ("reply", "mention", "order")
# DECISION: positive = harassment only visible across the thread (spec 06 goal).
POSITIVE = {"repeated_targeting", "pile_on"}
SEED = 20261205
MAX_CHARS = 280  # DECISION: chat-length messages only
BASE_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


class SessionMessage(BaseModel):
    id: str
    author_id: str
    text: str
    reply_to: str | None = None
    timestamp: str | None = None
    source_label: Label = "neutral"  # label of the source record (for failure analysis)


class Session(BaseModel):
    id: str
    dataset: str
    language: str
    pattern: Pattern
    structure: Structure
    label: int  # 1 = harassment session (repeated_targeting or pile_on)
    target: str | None = None
    offenders: list[str] = []
    messages: list[SessionMessage]


@dataclass
class Pools:
    neutral: list[tuple[str, str]]
    abusive: list[tuple[str, str]]  # hate, harassment
    mild: list[tuple[str, str]]  # offensive


def build_pools(records: list[Record], split: str = "test", language: str | None = None) -> Pools:
    keep = [
        r
        for r in records
        if r.split == split
        and not r.uncertain
        and len(r.text) <= MAX_CHARS
        and (language is None or r.language == language)
    ]
    pools = Pools(
        neutral=[(r.text, r.label) for r in keep if r.label == "neutral"],
        abusive=[(r.text, r.label) for r in keep if r.label in ("hate", "harassment")],
        mild=[(r.text, r.label) for r in keep if r.label == "offensive"],
    )
    for name in ("neutral", "abusive", "mild"):
        if not getattr(pools, name):
            raise ValueError(f"no {name} messages (split={split}, language={language})")
    return pools


def synth_session(
    rng: random.Random,
    pools: Pools,
    pattern: Pattern,
    structure: Structure,
    sid: str,
    n_messages: int,
    language: str,
    dataset: str = "synthetic",
) -> Session:
    authors = [f"u{k}" for k in range(1, 10)]
    rng.shuffle(authors)
    victim, bystanders, others = authors[0], authors[1:3], authors[3:]
    if pattern == "repeated_targeting":
        offenders = others[:1]
        attackers = offenders * rng.randint(3, 5)
    elif pattern == "pile_on":
        offenders = others[: rng.randint(3, 5)]
        attackers = list(offenders)
        rng.shuffle(attackers)
    elif pattern == "single_incident":
        offenders = others[:1]
        attackers = list(offenders)
    else:
        offenders, attackers = [], []
    total = max(n_messages, len(attackers) + 2)
    slots = set(rng.sample(range(1, total), len(attackers)))  # message 1 is the victim's post
    queue = iter(attackers)
    t = BASE_TIME + timedelta(days=rng.randint(0, 300))
    msgs: list[SessionMessage] = []
    last_victim: str | None = None
    for i in range(total):
        # >= 1 minute apart: every message falls in its own minute
        t += timedelta(minutes=rng.randint(1, 3), seconds=rng.randint(0, 59))
        mid = f"m{i + 1}"
        if i in slots:
            author = next(queue)
            strong = pattern == "single_incident" or rng.random() < 0.5
            text, label = rng.choice(pools.abusive if strong else pools.mild)
            reply = last_victim if structure == "reply" else None
            if structure == "mention":
                text = f"@{victim} {text}"
        else:
            author = victim if i == 0 else rng.choice([victim, *bystanders])
            text, label = rng.choice(pools.neutral)
            earlier = [m.id for m in msgs if m.author_id != author]
            reply = rng.choice(earlier) if structure == "reply" and earlier else None
        msgs.append(
            SessionMessage(
                id=mid,
                author_id=author,
                text=text,
                reply_to=reply,
                timestamp=t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                source_label=label,
            )
        )
        if author == victim:
            last_victim = mid
    return Session(
        id=sid,
        dataset=dataset,
        language=language,
        pattern=pattern,
        structure=structure,
        label=int(pattern in POSITIVE),
        target=victim if attackers else None,
        offenders=sorted(offenders),
        messages=msgs,
    )


def synth_sessions(
    pools: Pools,
    n: int,
    seed: int = SEED,
    language: str = "en",
    min_messages: int = 6,
    max_messages: int = 30,
    dataset: str = "synthetic",
) -> list[Session]:
    """n sessions cycling through every pattern, then every structure (balanced)."""
    rng = random.Random(f"{seed}:{language}")
    out = []
    for i in range(n):
        pattern = PATTERNS[i % len(PATTERNS)]
        structure = STRUCTURES[(i // len(PATTERNS)) % len(STRUCTURES)]
        n_msgs = rng.randint(min_messages, max_messages)
        sid = f"synth-{language}-{i:05d}"
        out.append(synth_session(rng, pools, pattern, structure, sid, n_msgs, language, dataset))
    return out


def read_sessions(path: Path) -> list[Session]:
    with open(path, encoding="utf-8") as f:
        return [Session.model_validate_json(line) for line in f if line.strip()]


def write_sessions(path: Path, sessions: list[Session]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in sessions:
            f.write(s.model_dump_json() + "\n")


def write_session_manifest(path: Path, sessions: list[Session]) -> str:
    h = hashlib.sha256()
    for s in sorted(sessions, key=lambda s: s.id):
        h.update(f"{s.id}\t{s.pattern}\t{s.structure}\t{s.label}\t{len(s.messages)}\n".encode())
    digest = h.hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{digest}  {len(sessions)} sessions\n")
    return digest


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Build synthetic labelled thread sessions")
    p.add_argument("--records", type=Path, nargs="+", required=True)
    p.add_argument("--languages", nargs="+", default=["en", "ur", "ur-Latn"])
    p.add_argument("--n-per-language", type=int, default=400)
    p.add_argument("--split", default="test")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, default=Path("data/processed/threads/synthetic.jsonl"))
    p.add_argument(
        "--manifest", type=Path, default=Path("ml/data/manifests/synthetic_threads.sha256")
    )
    a = p.parse_args(argv)
    records = [r for f in a.records for r in read_jsonl(f)]
    sessions: list[Session] = []
    for lang in a.languages:
        try:
            pools = build_pools(records, a.split, lang)
        except ValueError as e:
            print(f"skip {lang}: {e}")
            continue
        print(
            f"{lang}: pools neutral={len(pools.neutral)} abusive={len(pools.abusive)} "
            f"mild={len(pools.mild)}"
        )
        sessions += synth_sessions(pools, a.n_per_language, a.seed, lang)
    if not sessions:
        sys.exit("no sessions generated")
    write_sessions(a.out, sessions)
    print(f"{len(sessions)} sessions, manifest {write_session_manifest(a.manifest, sessions)[:12]}")


if __name__ == "__main__":
    main()
```

In `ml/moderation_ml/data/download.py`, add to `SOURCES` after `"ruold"`:

```python
    # Instagram cyberbullying sessions (Hosseinmardi et al.) for the thread detector
    # (docs/spec/06-thread-detector.md). Access is by request; the loader is written once the
    # file is in hand and its columns are known.
    "instagram_sessions": {
        "files": ["sessions.csv"],
        "fetch": _manual(
            "request the Instagram cyberbullying session dataset (Hosseinmardi et al.) from "
            "the dataset authors and save the session file they send as sessions.csv"
        ),
    },
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && ruff format . && ruff check . && pytest tests/test_synth_threads.py tests/test_download.py -v`
Expected: PASS

- [x] **Step 5: Spec note**

In `docs/spec/06-thread-detector.md`, under "Evaluation", add:

```markdown
<!-- added during Phase 4 --> Paths follow the package layout: `ml/moderation_ml/data/synth_threads.py` and `ml/moderation_ml/eval/evaluate_thread.py`. The `own` set is not ready, so synthetic sessions draw messages (≤ 280 characters) from the **test split** of the processed datasets, per language. Patterns are balanced: `none`, `single_incident`, `repeated_targeting` (one author, 3–5 attacks), `pile_on` (3–5 authors, one attack each). Half the attacks come from `offensive` (mild) messages. Structures are balanced too: `reply` (attacks reply to the victim), `mention` (`@victim`), `order` (no reply/mention, so the order heuristic must find the target). Session label 1 = `repeated_targeting` or `pile_on`. Instagram sessions: `download.py` has a manual entry; the loader is added when the file is obtained.
```

- [x] **Step 6: Commit**

```bash
git add ml/moderation_ml/data/synth_threads.py ml/moderation_ml/data/download.py ml/tests/test_synth_threads.py ml/tests/test_download.py docs/spec/06-thread-detector.md
git commit -m "feat(ml): synthetic labelled thread sessions; Instagram sessions manual entry"
```

### Task 6: Thread evaluation

**Files:**
- Create: `ml/moderation_ml/eval/evaluate_thread.py`, `ml/tests/test_evaluate_thread.py`

**Interfaces:**
- Consumes: `Session`, `SessionMessage`, `read_sessions`, `POSITIVE` (Task 5); `ThreadV1Detector` (Task 2); `StubTextDetector`, `OnnxTextDetector`, `detect_language` from `moderation_api`.
- Produces: `THRESHOLD = 0.5`; `SessionPrediction(id, score, pattern, offenders: list[str], targets: list[str], flagged_ids: list[str])`; `build_detector(kind: "stub" | "onnx", artifact: Path | None = None, model_file="model.onnx") -> ThreadV1Detector`; `predict_session(detector, session) -> SessionPrediction`; `failure_reason(session, pred, threshold=0.5) -> str | None` (one of `text_model_missed_attacks`, `target_misresolved`, `pattern_rule_not_met`, `below_threshold`, `single_strong_message`, `neutral_messages_flagged`, `other_false_positive`); `compute_thread_metrics(sessions, preds, threshold=0.5) -> dict` with keys `threshold, overall, per_language, per_structure, per_pattern, pattern_confusion, offender_precision_at_1, offender_coverage, target_accuracy, failures`; `latency_threads(sessions, size=50, n=30) -> list[list[ThreadMessage]]`; `measure_latency(detector, threads) -> {"n", "p50", "p95"}` (ms); CLI `python -m moderation_ml.eval.evaluate_thread`.

- [x] **Step 1: Write the failing test**

`ml/tests/test_evaluate_thread.py`:

```python
from moderation_ml.data.synth_threads import Session, SessionMessage
from moderation_ml.eval.evaluate_thread import (
    SessionPrediction,
    build_detector,
    compute_thread_metrics,
    failure_reason,
    latency_threads,
    measure_latency,
    predict_session,
)


def _msg(i, author, label="neutral", reply_to=None):
    text = "you stubharass" if label != "neutral" else "hello there"
    return SessionMessage(
        id=f"m{i}", author_id=author, text=text, reply_to=reply_to, source_label=label
    )


def _session(sid, pattern, label, msgs, offenders=(), target=None, structure="reply"):
    return Session(
        id=sid,
        dataset="synthetic",
        language="en",
        pattern=pattern,
        structure=structure,
        label=label,
        target=target,
        offenders=list(offenders),
        messages=msgs,
    )


REPEATED = _session(
    "s1",
    "repeated_targeting",
    1,
    [_msg(1, "u1")] + [_msg(i, "u2", "harassment", "m1") for i in (2, 3, 4)],
    ["u2"],
    "u1",
)
PILE = _session(
    "s2",
    "pile_on",
    1,
    [_msg(1, "u1")] + [_msg(i, f"u{i}", "harassment") for i in (2, 3, 4)],
    ["u2", "u3", "u4"],
    "u1",
    structure="order",
)
NONE = _session("s3", "none", 0, [_msg(1, "u1"), _msg(2, "u2", reply_to="m1")])
SINGLE = _session(
    "s4", "single_incident", 0, [_msg(1, "u1"), _msg(2, "u3", "harassment", "m1")], ["u3"], "u1"
)


def test_predict_session_with_stub_text_detector():
    det = build_detector("stub")
    p = predict_session(det, REPEATED)
    assert p.pattern == "repeated_targeting"
    assert p.offenders[0] == "u2" and p.targets[0] == "u1"
    assert p.score >= 0.5
    assert p.flagged_ids == ["m2", "m3", "m4"]
    # order structure: each attacker's target is the previous author, so the pile-on splits
    assert predict_session(det, PILE).pattern == "single_incident"


def test_metrics_and_failure_reasons():
    preds = [
        SessionPrediction(
            id="s1",
            score=0.99,
            pattern="repeated_targeting",
            offenders=["u2"],
            targets=["u1"],
            flagged_ids=["m2", "m3", "m4"],
        ),
        SessionPrediction(
            id="s2", score=0.2, pattern="none", offenders=[], targets=[], flagged_ids=[]
        ),
        SessionPrediction(
            id="s3", score=0.01, pattern="none", offenders=[], targets=[], flagged_ids=[]
        ),
        SessionPrediction(
            id="s4",
            score=0.63,
            pattern="single_incident",
            offenders=["u3"],
            targets=["u1"],
            flagged_ids=["m2"],
        ),
    ]
    m = compute_thread_metrics([REPEATED, PILE, NONE, SINGLE], preds)
    assert m["overall"] == {"n": 4, "positives": 2, "precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert m["offender_precision_at_1"] == 1.0
    assert m["offender_coverage"] == 0.5
    assert m["target_accuracy"] == 1.0
    assert m["pattern_confusion"]["pile_on"] == {"none": 1}
    assert m["per_pattern"]["single_incident"] == {"n": 1, "flagged_rate": 1.0}
    assert m["per_structure"]["order"]["n"] == 1
    assert m["failures"] == {"text_model_missed_attacks": 1, "single_strong_message": 1}


def test_failure_reason_target_and_pattern():
    misrouted = SessionPrediction(
        id="s2",
        score=0.3,
        pattern="single_incident",
        offenders=["u2"],
        targets=["u2"],
        flagged_ids=["m2", "m3", "m4"],
    )
    assert failure_reason(PILE, misrouted) == "target_misresolved"
    weak = SessionPrediction(
        id="s1",
        score=0.2,
        pattern="none",
        offenders=["u2"],
        targets=["u1"],
        flagged_ids=["m2", "m3", "m4"],
    )
    assert failure_reason(REPEATED, weak) == "pattern_rule_not_met"
    noisy = SessionPrediction(
        id="s3",
        score=0.6,
        pattern="single_incident",
        offenders=["u2"],
        targets=["u1"],
        flagged_ids=["m2"],
    )
    assert failure_reason(NONE, noisy) == "neutral_messages_flagged"
    assert failure_reason(REPEATED, weak.model_copy(update={"score": 0.9})) is None


def test_latency_threads_and_measure():
    threads = latency_threads([REPEATED, PILE, NONE, SINGLE], size=3, n=2)
    assert [len(t) for t in threads] == [3, 3]
    assert [m.id for m in threads[0]] == ["t0", "t1", "t2"]
    lat = measure_latency(build_detector("stub"), threads)
    assert lat["n"] == 2 and lat["p95"] >= lat["p50"] >= 0
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && pytest tests/test_evaluate_thread.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.eval.evaluate_thread'`

- [x] **Step 3: Write minimal implementation**

`ml/moderation_ml/eval/evaluate_thread.py`:

```python
"""Thread detector evaluation (docs/spec/06-thread-detector.md, Evaluation).

Session-level precision/recall/F1 of harassment_score >= 0.5, pattern confusion, offender and
target attribution, latency per 50-message thread, and a failure reason for every
misclassified session. Runs the API's own ThreadV1Detector over a text detector.
"""

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from moderation_api.detectors.base import DetectorInput, ThreadMessage
from moderation_api.detectors.thread import ThreadV1Detector
from moderation_api.langid import detect_language
from pydantic import BaseModel
from sklearn.metrics import precision_recall_fscore_support

from moderation_ml.data.synth_threads import POSITIVE, Session, read_sessions

THRESHOLD = 0.5


class SessionPrediction(BaseModel):
    id: str
    score: float
    pattern: str
    offenders: list[str]
    targets: list[str]
    flagged_ids: list[str]  # messages the text detector labelled non-neutral


def build_detector(kind: str, artifact: Path | None = None, model_file: str = "model.onnx"):
    if kind == "stub":
        from moderation_api.detectors.stub import StubTextDetector

        text = StubTextDetector()
    else:
        from moderation_api.detectors.text_onnx import OnnxTextDetector

        # Deferred, like the API: thread messages never get occlusion spans.
        text = OnnxTextDetector(str(artifact), model_file=model_file, defer_explanations=True)
    text.load()
    det = ThreadV1Detector(text, detect_language)
    det.load()
    return det


def _thread_messages(s: Session) -> list[ThreadMessage]:
    return [
        ThreadMessage(
            id=m.id, author_id=m.author_id, text=m.text, reply_to=m.reply_to, timestamp=m.timestamp
        )
        for m in s.messages
    ]


def predict_session(detector, s: Session) -> SessionPrediction:
    out = detector.predict(DetectorInput(messages=_thread_messages(s)))
    res = out.extra["thread"]
    return SessionPrediction(
        id=s.id,
        score=res.harassment_score,
        pattern=res.pattern,
        offenders=[a.author_id for a in res.offenders],
        targets=[a.author_id for a in res.targets],
        flagged_ids=[p.id for p in out.extra["messages"] if p.output.label != "neutral"],
    )


def failure_reason(s: Session, p: SessionPrediction, threshold: float = THRESHOLD) -> str | None:
    predicted = p.score >= threshold
    if predicted == bool(s.label):
        return None
    attacks = {m.id for m in s.messages if m.source_label != "neutral"}
    flagged = set(p.flagged_ids)
    if not predicted:  # missed harassment session
        if len(attacks & flagged) < 3:
            return "text_model_missed_attacks"
        if s.target not in p.targets:
            return "target_misresolved"
        if p.pattern not in POSITIVE:
            return "pattern_rule_not_met"
        return "below_threshold"
    if s.pattern == "single_incident":
        return "single_strong_message"
    if flagged - attacks:
        return "neutral_messages_flagged"
    return "other_false_positive"


def _prf(pairs, threshold: float) -> dict:
    if not pairs:
        return {"n": 0}
    y = [s.label for s, _ in pairs]
    yhat = [int(p.score >= threshold) for _, p in pairs]
    pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    return {
        "n": len(y),
        "positives": int(sum(y)),
        "precision": float(pr),
        "recall": float(rc),
        "f1": float(f1),
    }


def _grouped(pairs, key) -> dict[str, list]:
    out: dict[str, list] = defaultdict(list)
    for s, p in pairs:
        out[key(s)].append((s, p))
    return dict(sorted(out.items()))


def compute_thread_metrics(
    sessions: list[Session], preds: list[SessionPrediction], threshold: float = THRESHOLD
) -> dict:
    by_id = {p.id: p for p in preds}
    pairs = [(s, by_id[s.id]) for s in sessions]
    confusion: dict[str, Counter] = defaultdict(Counter)
    for s, p in pairs:
        confusion[s.pattern][p.pattern] += 1
    positives = [(s, p) for s, p in pairs if s.label == 1]
    attributed = [(s, p) for s, p in positives if p.offenders]
    targeted = [(s, p) for s, p in pairs if s.target and p.targets]
    failures = Counter(r for s, p in pairs if (r := failure_reason(s, p, threshold)))
    return {
        "threshold": threshold,
        "overall": _prf(pairs, threshold),
        "per_language": {
            k: _prf(v, threshold) for k, v in _grouped(pairs, lambda s: s.language).items()
        },
        "per_structure": {
            k: _prf(v, threshold) for k, v in _grouped(pairs, lambda s: s.structure).items()
        },
        "per_pattern": {
            k: {"n": len(v), "flagged_rate": sum(p.score >= threshold for _, p in v) / len(v)}
            for k, v in _grouped(pairs, lambda s: s.pattern).items()
        },
        "pattern_confusion": {k: dict(v) for k, v in sorted(confusion.items())},
        "offender_precision_at_1": (
            sum(p.offenders[0] in s.offenders for s, p in attributed) / len(attributed)
            if attributed
            else None
        ),
        "offender_coverage": len(attributed) / len(positives) if positives else None,
        "target_accuracy": (
            sum(p.targets[0] == s.target for s, p in targeted) / len(targeted) if targeted else None
        ),
        "failures": dict(failures),
    }


def latency_threads(
    sessions: list[Session], size: int = 50, n: int = 30
) -> list[list[ThreadMessage]]:
    """n threads of exactly `size` messages cut from the sessions' messages (ids t0..)."""
    pool = [m for s in sessions for m in s.messages]
    threads = []
    for k in range(n):
        start = (k * size) % max(len(pool) - size, 1)
        chunk = pool[start : start + size]
        if len(chunk) < size:
            break
        threads.append(
            [
                ThreadMessage(id=f"t{i}", author_id=m.author_id, text=m.text)
                for i, m in enumerate(chunk)
            ]
        )
    return threads


def measure_latency(detector, threads: list[list[ThreadMessage]]) -> dict:
    if not threads:
        return {"n": 0}
    detector.predict(DetectorInput(messages=threads[0]))  # warm-up
    ms = []
    for t in threads:
        t0 = time.perf_counter()
        detector.predict(DetectorInput(messages=t))
        ms.append((time.perf_counter() - t0) * 1000)
    q = statistics.quantiles(ms, n=100, method="inclusive") if len(ms) > 1 else [ms[0]] * 99
    return {"n": len(ms), "p50": round(q[49], 1), "p95": round(q[94], 1)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Evaluate the thread detector on labelled sessions")
    p.add_argument("--sessions", type=Path, default=Path("data/processed/threads/synthetic.jsonl"))
    p.add_argument("--text", choices=["stub", "onnx"], default="onnx")
    p.add_argument("--artifact", type=Path, default=Path("data/artifacts/text"))
    p.add_argument("--model-file", default="model.onnx")
    p.add_argument("--out", type=Path, default=Path("data/eval/thread/metrics.json"))
    p.add_argument("--failures", type=Path, default=Path("data/eval/thread/failures.jsonl"))
    p.add_argument("--latency-threads", type=int, default=30)
    a = p.parse_args(argv)
    sessions = read_sessions(a.sessions)
    det = build_detector(a.text, a.artifact, a.model_file)
    preds = [predict_session(det, s) for s in sessions]
    metrics = compute_thread_metrics(sessions, preds)
    metrics["model_version"] = det.version
    metrics["sessions_file"] = str(a.sessions)
    metrics["latency_50"] = measure_latency(det, latency_threads(sessions, 50, a.latency_threads))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(metrics, indent=2))
    a.failures.parent.mkdir(parents=True, exist_ok=True)
    by_id = {q.id: q for q in preds}
    with open(a.failures, "w", encoding="utf-8") as f:  # ids and numbers only, no text
        for s in sessions:
            q = by_id[s.id]
            reason = failure_reason(s, q)
            if reason:
                row = {
                    "id": s.id,
                    "language": s.language,
                    "pattern": s.pattern,
                    "structure": s.structure,
                    "label": s.label,
                    "score": q.score,
                    "predicted_pattern": q.pattern,
                    "reason": reason,
                }
                f.write(json.dumps(row) + "\n")
    keys = ("model_version", "overall", "offender_precision_at_1", "latency_50", "failures")
    print(json.dumps({k: metrics[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && ruff format . && ruff check . && pytest tests/test_evaluate_thread.py -v`
Expected: PASS (4 tests)

- [x] **Step 5: Commit**

```bash
git add ml/moderation_ml/eval/evaluate_thread.py ml/tests/test_evaluate_thread.py ml/tests/test_synth_threads.py
git commit -m "feat(ml): thread evaluation (session F1, attribution, latency, failure reasons)"
```

### Task 7: Generate sessions and evaluate (agent; owner where marked)

No new code. Produces the numbers and the failure analysis for the report. Run from the repo root in the ml environment (`make ml-install` done).

- [ ] **Step 1 (owner, optional, does not block):** request the Instagram cyberbullying session dataset from its authors (see the `instagram_sessions` note in `ml/moderation_ml/data/download.py`). If it arrives during the phase, write its loader (a new task: tests first, map its session labels to `Session.label`, `pattern="none"` when unknown), add it to this evaluation, and report it separately. If not, the report says evaluation is synthetic-only.
- [x] **Step 2: Generate synthetic sessions.**
  ```bash
  python -m moderation_ml.data.synth_threads --records data/processed/davidson.jsonl data/processed/hatexplain.jsonl data/processed/jigsaw.jsonl data/processed/ruhsold.jsonl data/processed/urdu_abusive.jsonl data/processed/hs_urdu.jsonl
  ```
  Expected: one pool-size line per language (a language whose test split lacks a pool is printed as `skip …`; record which in the report), then `N sessions, manifest …`. Commit only the manifest:
  ```bash
  git add ml/data/manifests/synthetic_threads.sha256
  git commit -m "chore(ml): synthetic thread session manifest"
  ```
- [x] **Step 3 (owner if no `HF_TOKEN` in the environment): text artifact.** Evaluation needs the deployed text model. If `data/artifacts/text/model.onnx` (or the file the Space uses via `TEXT_MODEL_FILE`) is missing, run `hf download Aynkhn/moderation-artifacts --include "text/*" --local-dir data/artifacts` (private repo; needs the owner's token). Agents without the token stop here, leave Steps 4–5 open, and continue with Tasks 8–9.
- [x] **Step 4: Evaluate.**
  ```bash
  python -m moderation_ml.eval.evaluate_thread --text onnx --artifact data/artifacts/text --model-file model.onnx
  ```
  (Use the same model file name as `TEXT_MODEL_FILE` on the Space.) Expected: prints `model_version` (`thread-v1+text-xlmr-…`), `overall`, `offender_precision_at_1`, `latency_50`, `failures`; writes `data/eval/thread/metrics.json` and `failures.jsonl`. Gates: `overall.f1 ≥ 0.70` and `latency_50.p95 < 1500` (laptop CPU). If p95 ≥ 1500: re-run with the other model file (int8 vs fp32, via `--model-file`) and record both runs. The `ONNX_THREADS` comparison happens on the Space in Task 10. Do **not** change spec 06 constants to raise F1.
- [x] **Step 5: Failure analysis.** From `metrics.json` and `failures.jsonl` (ids and numbers only, so no raw text goes into the report), write the analysis for the report: F1 per language and per structure; `pattern_confusion`; counts per failure reason, each with a one-paragraph explanation of the mechanism. Expected mechanisms: `single_strong_message` (one strong message gives 0.9 × 0.7 = 0.63 ≥ 0.5 by spec 06's multiplier), `target_misresolved` under the `order` structure (each pile-on attacker "targets" the previous attacker), `pattern_rule_not_met` (mild attacks: offensive weight is 0.5 × p, so the mean stays below 0.5), and `text_model_missed_attacks` (per-message recall). Also say why synthetic sessions overstate real-world performance: messages are independent comments stitched together, and attack texts come from labelled abusive datasets.

## Track C — Console

### Task 8: Console thread client (types, parsing, layout)

**Files:**
- Create: `apps/console/src/lib/thread.ts`, `apps/console/src/lib/thread.test.ts`
- Modify: `apps/console/src/lib/types.ts`

**Interfaces:**
- Consumes: `apiFetch` from `src/lib/api.ts`; API response from Task 4.
- Produces (types.ts): `ThreadMessageIn`, `ThreadAuthor`, `ThreadEdge`, `ThreadPattern`, `ThreadModerationResponse`. (thread.ts): `parseThread(input: string): ThreadMessageIn[]`; `type Point = { x: number; y: number }`; `circleLayout(ids: string[], size: number): Record<string, Point>`; `edgeWidth(weight: number, max: number): number` (1–6); `shorten(from: Point, to: Point, pad: number): Point`; `graphAuthors(messages: ThreadMessageIn[], edges: ThreadEdge[]): string[]`; `moderateThread(messages, language, key): Promise<ThreadModerationResponse>`.

- [x] **Step 1: Write the failing test**

`apps/console/src/lib/thread.test.ts`:

```ts
import { afterEach, expect, it, vi } from "vitest";
import {
  circleLayout,
  edgeWidth,
  graphAuthors,
  moderateThread,
  parseThread,
  shorten,
} from "./thread";

afterEach(() => vi.unstubAllGlobals());

it("parses one message per line with optional replies", () => {
  expect(parseThread("u1: hello\n\nu2 > m1: you: there\n u3: @u1 hi ")).toEqual([
    { id: "m1", author_id: "u1", text: "hello", reply_to: null },
    { id: "m2", author_id: "u2", text: "you: there", reply_to: "m1" },
    { id: "m3", author_id: "u3", text: "@u1 hi", reply_to: null },
  ]);
});

it("rejects malformed lines and replies to unknown messages", () => {
  expect(() => parseThread("u1 hello")).toThrow(/Line 1/);
  expect(() => parseThread("u1: a\nu2 > m5: b")).toThrow(/Line 2.*m5/);
});

it("places authors on a circle, first at the top", () => {
  expect(circleLayout(["a", "b", "c", "d"], 200)).toEqual({
    a: { x: 100, y: 24 },
    b: { x: 176, y: 100 },
    c: { x: 100, y: 176 },
    d: { x: 24, y: 100 },
  });
  expect(circleLayout(["a"], 200)).toEqual({ a: { x: 100, y: 100 } });
});

it("scales edge width and shortens arrows", () => {
  expect(edgeWidth(1, 1)).toBe(6);
  expect(edgeWidth(0.5, 1)).toBe(3.5);
  expect(edgeWidth(2, 0)).toBe(1);
  expect(shorten({ x: 0, y: 0 }, { x: 10, y: 0 }, 2)).toEqual({ x: 8, y: 0 });
  expect(shorten({ x: 1, y: 1 }, { x: 1, y: 1 }, 2)).toEqual({ x: 1, y: 1 });
});

it("lists authors in order of appearance, then edge-only authors", () => {
  const msgs = parseThread("u1: a\nu2: b\nu1: c");
  const edges = [{ source: "u2", target: "u9", weight: 1, count: 1, message_ids: ["m2"] }];
  expect(graphAuthors(msgs, edges)).toEqual(["u1", "u2", "u9"]);
});

it("posts the thread as JSON with the key", async () => {
  const f = vi
    .fn<typeof fetch>()
    .mockResolvedValue(new Response(JSON.stringify({ request_id: "req_1" }), { status: 200 }));
  vi.stubGlobal("fetch", f);
  const msgs = parseThread("u1: a\nu2 > m1: b");
  await moderateThread(msgs, "auto", "mk_test_x");
  const [url, init] = f.mock.calls[0];
  expect(String(url)).toMatch(/\/v1\/moderate\/thread$/);
  expect(init?.method).toBe("POST");
  expect(JSON.parse(String(init?.body))).toEqual({ messages: msgs, language: "auto" });
  expect((init?.headers as Record<string, string>).Authorization).toBe("Bearer mk_test_x");
});
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/console && npx vitest run src/lib/thread.test.ts`
Expected: FAIL with `Failed to resolve import "./thread"`

- [x] **Step 3: Write minimal implementation**

Append to `apps/console/src/lib/types.ts`:

```ts
export type ThreadMessageIn = {
  id: string;
  author_id: string;
  text: string;
  reply_to: string | null;
  timestamp?: string | null;
};

export type ThreadAuthor = { author_id: string; score: number; message_ids: string[] };

export type ThreadEdge = {
  source: string;
  target: string;
  weight: number;
  count: number;
  message_ids: string[];
};

export type ThreadPattern = "none" | "single_incident" | "repeated_targeting" | "pile_on";

export type ThreadModerationResponse = {
  request_id: string;
  model_version: string;
  messages: {
    id: string;
    language_detected: string;
    decision: Decision;
    explanation: Explanation;
  }[];
  thread: {
    harassment_score: number;
    severity: string;
    recommended_action: string;
    targets: ThreadAuthor[];
    offenders: ThreadAuthor[];
    pattern: ThreadPattern;
    edges: ThreadEdge[];
  };
  latency_ms: number;
  created_at: string;
};
```

`apps/console/src/lib/thread.ts`:

```ts
import { apiFetch } from "@/lib/api";
import type { ThreadEdge, ThreadMessageIn, ThreadModerationResponse } from "@/lib/types";

const LINE = /^([^\s:>]+)\s*(?:>\s*(\S+?))?\s*:\s*(.+)$/;

/** One message per line: `author: text`, or `author > m2: text` to reply to message m2.
 *  Messages are numbered m1, m2, … in order; blank lines are skipped. */
export function parseThread(input: string): ThreadMessageIn[] {
  const out: ThreadMessageIn[] = [];
  input.split("\n").forEach((raw, i) => {
    const line = raw.trim();
    if (!line) return;
    const m = LINE.exec(line);
    if (!m) throw new Error(`Line ${i + 1}: write it as "author: message" or "author > m1: message"`);
    const replyTo = m[2] ?? null;
    if (replyTo && !out.some((o) => o.id === replyTo)) {
      throw new Error(`Line ${i + 1}: there is no earlier message ${replyTo}`);
    }
    out.push({ id: `m${out.length + 1}`, author_id: m[1], text: m[3].trim(), reply_to: replyTo });
  });
  return out;
}

export type Point = { x: number; y: number };

// `+ 0` turns -0 into 0.
const r2 = (v: number) => Math.round(v * 100) / 100 + 0;

/** Authors evenly on a circle, first at the top, clockwise. */
export function circleLayout(ids: string[], size: number): Record<string, Point> {
  const c = size / 2;
  const rad = ids.length > 1 ? size * 0.38 : 0;
  return Object.fromEntries(
    ids.map((id, i) => {
      const a = (2 * Math.PI * i) / ids.length - Math.PI / 2;
      return [id, { x: r2(c + rad * Math.cos(a)), y: r2(c + rad * Math.sin(a)) }];
    }),
  );
}

/** Stroke width 1–6, proportional to the edge's share of the heaviest edge. */
export function edgeWidth(weight: number, max: number): number {
  return max <= 0 ? 1 : 1 + 5 * Math.min(weight / max, 1);
}

/** Moves `to` back towards `from` by `pad`, so an arrowhead stops at the node's edge. */
export function shorten(from: Point, to: Point, pad: number): Point {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const len = Math.hypot(dx, dy);
  if (len === 0) return to;
  const k = Math.max(len - pad, 0) / len;
  return { x: r2(from.x + dx * k), y: r2(from.y + dy * k) };
}

/** Authors in order of first message, then authors that appear only in edges. */
export function graphAuthors(messages: ThreadMessageIn[], edges: ThreadEdge[]): string[] {
  const seen: string[] = [];
  for (const id of [
    ...messages.map((m) => m.author_id),
    ...edges.flatMap((e) => [e.source, e.target]),
  ]) {
    if (!seen.includes(id)) seen.push(id);
  }
  return seen;
}

export function moderateThread(messages: ThreadMessageIn[], language: string, key: string) {
  return apiFetch<ThreadModerationResponse>(
    "/v1/moderate/thread",
    { method: "POST", body: JSON.stringify({ messages, language }) },
    key,
  );
}
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd apps/console && npx vitest run src/lib/thread.test.ts && npm run typecheck`
Expected: PASS (6 tests); typecheck clean

- [x] **Step 5: Commit**

```bash
git add apps/console/src/lib/types.ts apps/console/src/lib/thread.ts apps/console/src/lib/thread.test.ts
git commit -m "feat(console): thread client (parse, graph layout, moderateThread)"
```

### Task 9: Playground Thread tab with graph view

**Files:**
- Create: `apps/console/src/components/thread-graph.tsx`, `apps/console/src/components/thread-playground.tsx`, `apps/console/e2e/playground-thread.spec.ts`
- Modify: `apps/console/src/app/playground/page.tsx`, `apps/console/playwright.config.ts`

**Interfaces:**
- Consumes: Task 8 exports; `FeedbackDialog`, `Badge`, `Card*`, `Button`, `Label`, `Textarea` (existing components).
- Produces: `ThreadGraph({ authors, edges, offenders, targets })` with `data-testid="graph-node"` (`data-author`) and `data-testid="graph-edge"` (`data-source`, `data-target`); `ThreadPlayground({ apiKey })` with textarea label "Thread messages", button "Moderate thread", test ids `thread-pattern`, `thread-score`, `thread-offenders`, `thread-targets`, `message-label`.

- [x] **Step 1: Write the failing E2E test**

`apps/console/e2e/playground-thread.spec.ts`:

```ts
import { expect, test } from "@playwright/test";
import { signIn } from "./session";

test("moderate a thread and see the abuse graph", async ({ page }) => {
  await signIn(page, "/keys", "u_thread");
  await page.getByRole("button", { name: "Create key" }).click();
  await page.getByLabel("Name").fill("threads");
  await page.getByRole("button", { name: "Create", exact: true }).click();
  const key = (await page.getByTestId("new-key").textContent())!.trim();
  await page.getByRole("button", { name: "Done" }).click();

  await page.goto("/playground");
  await page.getByLabel("API key").fill(key);
  await page.getByRole("tab", { name: "Thread" }).click();
  await page
    .getByLabel("Thread messages")
    .fill(
      [
        "u1: hello everyone",
        "u2 > m1: you stubharass",
        "u3: nice weather",
        "u2 > m1: stubharass again",
        "u2 > m1: still stubharass",
      ].join("\n"),
    );
  await page.getByRole("button", { name: "Moderate thread" }).click();
  await expect(page.getByTestId("thread-pattern")).toHaveText("repeated_targeting");
  await expect(page.getByTestId("thread-offenders")).toHaveText("u2");
  await expect(page.getByTestId("thread-targets")).toHaveText("u1");
  await expect(page.getByTestId("graph-node")).toHaveCount(3);
  await expect(
    page.locator('[data-testid="graph-edge"][data-source="u2"][data-target="u1"]'),
  ).toHaveCount(1);
  await expect(page.getByTestId("message-label")).toHaveCount(5);
});
```

In `apps/console/playwright.config.ts`, add to the API web server `env`: `THREAD_DETECTOR: "stub",`.

- [x] **Step 2: Run it to verify it fails**

Run: `cd apps/console && E2E_PYTHON=../api/.venv/Scripts/python npx playwright test e2e/playground-thread.spec.ts`
Expected: FAIL. `getByRole('tab', { name: 'Thread' })` is not found (timeout).

- [x] **Step 3: Write the components and the tab**

`apps/console/src/components/thread-graph.tsx`:

```tsx
import { circleLayout, edgeWidth, shorten } from "@/lib/thread";
import type { ThreadEdge } from "@/lib/types";

const SIZE = 320;
const R = 18;

export function ThreadGraph({
  authors,
  edges,
  offenders,
  targets,
}: {
  authors: string[];
  edges: ThreadEdge[];
  offenders: string[];
  targets: string[];
}) {
  const pos = circleLayout(authors, SIZE);
  const max = Math.max(0, ...edges.map((e) => e.weight));
  return (
    <svg
      viewBox={`0 0 ${SIZE} ${SIZE}`}
      className="w-full max-w-sm rounded-md border"
      role="img"
      aria-label="Who targeted whom: arrows point from author to target; thicker means more severe"
    >
      <defs>
        <marker
          id="thread-arrow"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0,0 L10,5 L0,10 z" fill="context-stroke" />
        </marker>
      </defs>
      {edges.map((e) => {
        const a = pos[e.source];
        const b = pos[e.target];
        if (!a || !b) return null;
        const end = shorten(a, b, R + 4);
        const abusive = e.count > 0;
        return (
          <line
            key={`${e.source}->${e.target}`}
            data-testid="graph-edge"
            data-source={e.source}
            data-target={e.target}
            x1={a.x}
            y1={a.y}
            x2={end.x}
            y2={end.y}
            stroke="currentColor"
            strokeWidth={edgeWidth(e.weight, max)}
            opacity={abusive ? 1 : 0.35}
            className={abusive ? "text-destructive" : "text-muted-foreground"}
            markerEnd="url(#thread-arrow)"
          >
            <title>{`${e.source} → ${e.target}: ${e.count} flagged, weight ${e.weight.toFixed(2)}`}</title>
          </line>
        );
      })}
      {authors.map((id) => {
        const p = pos[id];
        const offender = offenders.includes(id);
        const target = targets.includes(id);
        return (
          <g key={id} data-testid="graph-node" data-author={id}>
            <circle
              cx={p.x}
              cy={p.y}
              r={R}
              strokeWidth={target ? 3 : 1.5}
              className={
                offender
                  ? "fill-destructive/20 stroke-destructive"
                  : target
                    ? "fill-muted stroke-foreground"
                    : "fill-background stroke-muted-foreground"
              }
            />
            <text
              x={p.x}
              y={p.y}
              textAnchor="middle"
              dominantBaseline="central"
              className="fill-foreground text-[10px]"
            >
              {id.length > 6 ? `${id.slice(0, 5)}…` : id}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
```

`apps/console/src/components/thread-playground.tsx`:

```tsx
"use client";

import { useState } from "react";
import { toast } from "sonner";
import { FeedbackDialog } from "@/components/feedback-dialog";
import { ThreadGraph } from "@/components/thread-graph";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ApiProblem } from "@/lib/api";
import { graphAuthors, moderateThread, parseThread } from "@/lib/thread";
import type { ThreadMessageIn, ThreadModerationResponse } from "@/lib/types";

const LANGS = [
  ["auto", "Detect per message"],
  ["en", "English"],
  ["ur", "Urdu"],
  ["ur-Latn", "Roman Urdu"],
] as const;

const LABEL_VARIANT = {
  hate: "destructive",
  harassment: "destructive",
  offensive: "secondary",
  neutral: "outline",
} as const;

const PLACEHOLDER = "u1: first message\nu2 > m1: a reply to message 1\nu3: @u1 a mention";

export function ThreadPlayground({ apiKey }: { apiKey: string }) {
  const [input, setInput] = useState("");
  const [language, setLanguage] = useState("auto");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{
    messages: ThreadMessageIn[];
    res: ThreadModerationResponse;
  } | null>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    let messages: ThreadMessageIn[];
    try {
      messages = parseThread(input);
    } catch (err) {
      toast.error((err as Error).message);
      return;
    }
    if (messages.length < 2) {
      toast.error("A thread needs at least 2 messages");
      return;
    }
    setBusy(true);
    try {
      const res = await moderateThread(messages, language, apiKey);
      setResult({ messages, res });
    } catch (err) {
      toast.error(
        err instanceof ApiProblem ? `${err.problem.title}: ${err.problem.detail}` : String(err),
      );
    } finally {
      setBusy(false);
    }
  }

  const t = result?.res.thread;
  const byId = new Map(result?.messages.map((m) => [m.id, m]) ?? []);
  const names = (xs: { author_id: string }[]) => xs.map((x) => x.author_id).join(", ") || "none";

  return (
    <div className="grid gap-8 md:grid-cols-2">
      <form onSubmit={submit} className="space-y-4">
        <div className="space-y-2">
          <Label htmlFor="thread-input">Thread messages</Label>
          <Textarea
            id="thread-input"
            rows={10}
            required
            placeholder={PLACEHOLDER}
            value={input}
            onChange={(e) => setInput(e.target.value)}
          />
          <p className="text-xs text-muted-foreground">
            One message per line: <code>author: text</code>. Reply to a message with{" "}
            <code>author &gt; m2: text</code>. Messages are numbered m1, m2, … in order.
          </p>
        </div>
        <div className="space-y-2">
          <Label htmlFor="thread-lang">Message language</Label>
          <select
            id="thread-lang"
            className="h-9 w-full rounded-md border bg-background px-3 text-sm"
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
          >
            {LANGS.map(([v, l]) => (
              <option key={v} value={v}>
                {l}
              </option>
            ))}
          </select>
        </div>
        <Button type="submit" disabled={busy || !apiKey || !input.trim()}>
          {busy ? "Checking…" : "Moderate thread"}
        </Button>
      </form>

      <section className="space-y-4" aria-live="polite">
        {result && t ? (
          <>
            <Card>
              <CardHeader className="flex flex-row items-center gap-3">
                <CardTitle className="text-base">Thread</CardTitle>
                <Badge
                  data-testid="thread-pattern"
                  variant={t.pattern === "none" ? "outline" : "destructive"}
                >
                  {t.pattern}
                </Badge>
              </CardHeader>
              <CardContent className="text-sm">
                <dl className="grid grid-cols-2 gap-x-4 gap-y-1">
                  <dt className="text-muted-foreground">Harassment score</dt>
                  <dd data-testid="thread-score">{Math.round(t.harassment_score * 100)}%</dd>
                  <dt className="text-muted-foreground">Severity</dt>
                  <dd>{t.severity}</dd>
                  <dt className="text-muted-foreground">Recommended action</dt>
                  <dd>{t.recommended_action}</dd>
                  <dt className="text-muted-foreground">Offenders</dt>
                  <dd data-testid="thread-offenders">{names(t.offenders)}</dd>
                  <dt className="text-muted-foreground">Targets</dt>
                  <dd data-testid="thread-targets">{names(t.targets)}</dd>
                </dl>
              </CardContent>
            </Card>
            <ThreadGraph
              authors={graphAuthors(result.messages, t.edges)}
              edges={t.edges}
              offenders={t.offenders.map((o) => o.author_id)}
              targets={t.targets.map((o) => o.author_id)}
            />
            <ol className="space-y-1 text-sm">
              {result.res.messages.map((m) => (
                <li key={m.id} className="flex items-start gap-2">
                  <span className="w-8 font-mono text-xs text-muted-foreground">{m.id}</span>
                  <span className="font-medium">{byId.get(m.id)?.author_id}</span>
                  <span className="flex-1 break-words">{byId.get(m.id)?.text}</span>
                  <Badge data-testid="message-label" variant={LABEL_VARIANT[m.decision.label]}>
                    {m.decision.label}
                  </Badge>
                </li>
              ))}
            </ol>
            <p className="text-xs text-muted-foreground">
              {result.res.model_version} · {result.res.latency_ms} ms ·{" "}
              <span className="font-mono">{result.res.request_id}</span>
            </p>
            <FeedbackDialog requestId={result.res.request_id} apiKey={apiKey} />
          </>
        ) : (
          <p className="text-sm text-muted-foreground">Results appear here.</p>
        )}
      </section>
    </div>
  );
}
```

`apps/console/src/app/playground/page.tsx`: add the import and the tab:

```tsx
import { ThreadPlayground } from "@/components/thread-playground";
```

```tsx
        <TabsList>
          <TabsTrigger value="text">Text</TabsTrigger>
          <TabsTrigger value="image">Image</TabsTrigger>
          <TabsTrigger value="thread">Thread</TabsTrigger>
        </TabsList>
```

and after the image `TabsContent`:

```tsx
        <TabsContent value="thread">
          <ThreadPlayground apiKey={apiKey} />
        </TabsContent>
```

If `fill="context-stroke"` in the marker renders black in the browser you check with, replace it with `fill="currentColor"` and add `className="text-destructive"` to the `<marker>`.

- [x] **Step 4: Run all console checks**

Run: `cd apps/console && npm test && npm run typecheck && npx eslint src && E2E_PYTHON=../api/.venv/Scripts/python npx playwright test`
Expected: PASS. The existing text and image playground specs still pass: inactive tab panels are not mounted, so "Moderate" and "Moderate image" stay unique.

- [x] **Step 5: Commit**

```bash
git add apps/console/src apps/console/e2e/playground-thread.spec.ts apps/console/playwright.config.ts
git commit -m "feat(console): playground Thread tab with abuse graph view"
```

## Track D — Deploy and exit

### Task 10: k6, deploy, report, gates

**Files:**
- Create: `infra/k6/thread.js`, `docs/phase-reports/phase4.md`
- Modify: `docs/spec/14-roadmap-gates.md` (plan link, ticks), `docs/superpowers/plans/README.md` (status)

- [x] **Step 1: k6 script** `infra/k6/thread.js`

```js
import http from "k6/http";
import { check } from "k6";

// One user, sequential requests: measures per-thread latency (spec 14: p95 < 1.5 s for 50).
export const options = {
  vus: 1,
  iterations: Number(__ENV.ITERATIONS || 100),
  thresholds: { http_req_duration: ["p(95)<1500"], http_req_failed: ["rate<0.01"] },
};
const BASE = __ENV.API_BASE_URL || "http://localhost:8000";
const KEY = __ENV.API_KEY;
const N = Number(__ENV.MESSAGES || 50);
const texts = open("./samples.txt").split("\n").filter(Boolean);

function thread() {
  const msgs = [];
  for (let i = 0; i < N; i++) {
    msgs.push({
      id: `m${i + 1}`,
      author_id: `u${(i % 5) + 1}`,
      text: texts[Math.floor(Math.random() * texts.length)],
      reply_to: i > 0 && Math.random() < 0.5 ? `m${1 + Math.floor(Math.random() * i)}` : null,
      timestamp: null,
    });
  }
  return msgs;
}

export default function () {
  const res = http.post(`${BASE}/v1/moderate/thread`, JSON.stringify({ messages: thread() }), {
    headers: { "content-type": "application/json", Authorization: `Bearer ${KEY}` },
  });
  check(res, {
    "200": (r) => r.status === 200,
    "has model_version": (r) => r.status === 200 && r.json("model_version") !== undefined,
    "all messages": (r) => r.status === 200 && r.json("messages").length === N,
  });
}

export function handleSummary(data) {
  return { [__ENV.SUMMARY_PATH || "infra/k6/results/latest-thread.json"]: JSON.stringify(data, null, 2) };
}
```

`samples.txt` holds the committed synthetic sample sentences already used by `text.js`, so no raw user content is involved.

- [ ] **Step 2 (owner): Deploy.** On the Hugging Face Space set `THREAD_DETECTOR=v1` (optionally `REQUIRE_DETECTORS=text,thread`) and redeploy (push to `main` after the phase branch is merged, as for earlier phases). Wait for `RUNNING`; `curl https://<space>.hf.space/health` → `"thread": "ok"`.
- [ ] **Step 3 (owner): Smoke test.** In the console playground Thread tab, moderate three threads you write yourself: a calm conversation, one author repeatedly insulting another, and several authors piling on one. Record pattern, offenders, targets, score and latency for each. Do not paste real collected comments into the report.
- [ ] **Step 4 (owner or agent with the API key): Latency.** `k6 run -e API_BASE_URL=https://<space>.hf.space -e API_KEY=… -e SUMMARY_PATH=infra/k6/results/<date>-thread.json infra/k6/thread.js`, then query server-side `latency_ms` p50/p95 for `endpoint = 'thread'` in that window. Exit check: p95 < 1.5 s for 50 messages. If not met, record the laptop figure from Task 7 next to it, then try `ONNX_THREADS` = 2 vs 4 on the Space and document.
- [x] **Step 5: Report and gates.** Create `docs/phase-reports/phase4.md` with: what shipped (endpoint, detector, console tab); synthetic dataset (languages, pool sizes, session counts per pattern/structure, manifest hash, limitation that it is synthetic); metrics from Task 7 (overall and per-language/structure F1, pattern confusion, offender precision@1 and coverage, target accuracy); the failure analysis (Task 7 Step 5); latency (Task 7 laptop, k6 and server-side from this task); Instagram status (obtained or not); known gaps. In `docs/spec/14-roadmap-gates.md`, add under `## Phase 4 — Thread detection` the line `Plan: \`docs/superpowers/plans/2026-12-10-phase4-thread-detection.md\``. Tick the boxes that are met; leave the others open with a one-line reason. For F1, the box is met by F1 ≥ 0.70 **or** the written failure analysis. In `docs/superpowers/plans/README.md`, set Phase 4's plan to `2026-12-10-phase4-thread-detection.md` and its status to `done` or `in progress`. (The owner moves this plan file from `.superpowers/sdd/pending-plans/` to `docs/superpowers/plans/` when approving it.)
- [x] **Step 6: Commit**

```bash
git add infra/k6/thread.js infra/k6/results docs/phase-reports/phase4.md docs/spec/14-roadmap-gates.md docs/superpowers/plans/README.md
git commit -m "docs: Phase 4 thread detection results, latency and exit status"
```

---

## Phase 4 exit checklist

- [ ] `/v1/moderate/thread` live (Tasks 4, 10)
- [x] Patterns and offender attribution tested on synthetic sessions (unit: Tasks 1, 2, 4, 6; dataset: Tasks 5, 7) and Instagram sessions if obtained (Task 7 Step 1)
- [x] Session-level F1 ≥ 0.70, or the documented failure analysis (Tasks 7, 10)
- [ ] p95 < 1.5 s for 50 messages (Task 7 laptop, Task 10 k6 + server-side)
- [x] Console playground Thread tab with graph view; Playwright passes (Task 9)

## Self-review notes

- Spec 06 coverage: input 2–200 with missing reply structure (T1 order/mention fallback, T4 limits); step 1 batched per-message scoring (T2, batches of 32); step 2 target resolution incl. display-name map (T1, T2 `context`, T4 `context.display_names`); step 3 graph weights and `n_ab` (T1); step 4 patterns with the exact thresholds and the minutes rule (T1); step 5 score with multipliers, clipped (T1); step 6 policy engine (T4, Decision 1); step 7 targets/offenders/message_ids/pattern (T1, T4); `model_version` format (T2); evaluation dataset (T5 synthetic, Instagram manual entry), metrics P/R/F1 at 0.5, offender precision, latency per 50 messages (T6, T7); exit wording (T7, T10). The learned session model is "Later (not v1)" and not planned.
- Spec 02 coverage: request shape, 2–200, unique ids, reply_to in list, opaque author ids, `language` 422, 413 for > 200, response fields `request_id, model_version, messages[{id, language_detected, decision, explanation}], thread{harassment_score, severity, recommended_action, targets, offenders, pattern}, latency_ms, created_at` (T4); additions `context`, `edges`, `skipped` documented (T4 spec note).
- Spec 03: `requests.endpoint = "thread"`, thread-level label, `input_text` = JSON of messages (T4). Spec 04: `THREAD_DETECTOR none|stub|v1`, `/health` `thread` status (T3). Spec 10: playground Thread tab with graph, authors as nodes, weighted edges (T9). Spec 11: `thread.js` p95 < 1.5 s threshold (T10), new timeout var (T3).
- Types used across tasks: `ThreadResult`/`AuthorScore`/`Edge` field names (T1) are copied into `ThreadAuthorOut`/`ThreadEdgeOut` via `model_dump()` (T4) and mirrored in console `ThreadAuthor`/`ThreadEdge` (T8). `MessageResult.id/language/normalized_text/output` (T2) are read in T4 and T6. `out.extra["thread"]`/`["messages"]` keys are the same in T2, T4 and T6. `Session`/`SessionMessage` fields (T5) are used in T6. Pattern literals are identical in T1, T4, T5 and T8.
- Independence: Phase 2 is used only via `normalize()`; Phase 3 only via `decide()`/`review_reason()`/`record_request()` (Global Constraints say how to adapt if their signatures change). No data-model migration is needed.
