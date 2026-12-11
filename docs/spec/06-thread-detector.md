# 06 — Thread detector

Goal: detect harassment that is only visible across a conversation — one author repeatedly targeting another, or many authors piling on one — even when each message alone is mild.

## Input

`DetectorInput.messages`: 2–200 `ThreadMessage` (id, author_id, text, reply_to, timestamp). Reply structure may be missing (`reply_to` all null); the detector then uses order and @-mention heuristics.

## Algorithm (v1, no new training)

1. **Per-message scoring.** Run the text detector on every message (batched). Keep `scores`, `label`, `target_groups`.
2. **Target resolution.** For each message `m`, the target author is: the author of `reply_to` if present; else the author named by an `@mention` that matches another author_id or a display-name map supplied in `context`; else the author of the previous message by a different author.
3. **Directed abuse graph.** Nodes = authors; edge `(a → b)` with weight = sum over messages from `a` targeting `b` of `max(scores.harassment, scores.hate, 0.5 * scores.offensive)`; count `n_ab` of such messages with `label != neutral`.
4. **Pattern rules.**
   - `repeated_targeting`: some edge with `n_ab ≥ 3` and mean message severity ≥ 0.5, spread over ≥ 2 distinct minutes if timestamps exist.
   - `pile_on`: some author `b` with ≥ 3 distinct `a` having `n_ab ≥ 1` and `label != neutral` within the thread.
   - `single_incident`: at least one message with `label in {hate, harassment}` but no pattern.
   - `none`: otherwise.
5. **Thread harassment score.** `max over edges of (1 − Π(1 − w_i))` using per-message weights `w_i` on that edge, times a pattern multiplier (`repeated_targeting` 1.0, `pile_on` 1.0, `single_incident` 0.7, `none` 0.3), clipped to [0, 1].
6. **Severity / action.** Through the policy engine with label `harassment` and `scores.harassment = thread score` (`09-review-governance.md`).
7. **Outputs.** `targets` (authors sorted by incoming weight), `offenders` (authors sorted by outgoing weight), `message_ids` per author, `pattern`.

`model_version = f"thread-v1+{text_detector.version}"`.

<!-- added during Phase 4 --> Implementation details (`apps/api/moderation_api/detectors/thread_graph.py`, `thread.py`):
- Message order is the list order. A reply to one's own message has no target (no self-edges). When an @mention matches both an author id and a display name, the author id wins.
- "Mean message severity" is the mean weight of the edge's non-neutral messages. The minutes rule is skipped when any of them has no timestamp. `repeated_targeting` is checked before `pile_on`.
- `targets`/`offenders` list only authors with ≥ 1 non-neutral message on an incoming/outgoing edge. `score` is the noisy-OR of those message weights. `message_ids` are those messages in thread order.
- Step 6: the thread label is `harassment` when the score is ≥ 0.5, else `neutral` (`scores.harassment = score`, `scores.neutral = 1 − score`), and that label goes through the policy engine. Always passing `harassment` would flag a near-zero thread as `medium`/`flag`.
- Per-message explanations are the text detector's synchronous ones; a deferred (`pending`) explanation is reported as `skipped`.

## Evaluation

Dataset: Instagram cyberbullying sessions (Hosseinmardi et al.; 2,218 sessions, session-level labels; 2025 comment-level annotations where available). Download instructions in `ml/data/download.py` (requires a request to the dataset authors; if unavailable, build a synthetic set with `ml/data/synth_threads.py` from `own` messages and document the limitation).

Metrics (`ml/eval/evaluate_thread.py`): precision/recall/F1 of `harassment_score ≥ 0.5` against session labels; precision of `offenders[0]` against annotated bully where available; latency per 50-message thread (target p95 < 1.5 s on CPU).

<!-- added during Phase 4 --> Paths follow the package layout: `ml/moderation_ml/data/synth_threads.py` and `ml/moderation_ml/eval/evaluate_thread.py`. The `own` set is not ready, so synthetic sessions draw messages (≤ 280 characters) from the **test split** of the processed datasets, per language. Patterns are balanced: `none`, `single_incident`, `repeated_targeting` (one author, 3–5 attacks), `pile_on` (3–5 authors, one attack each). Half the attacks come from `offensive` (mild) messages. Structures are balanced too: `reply` (attacks reply to the victim), `mention` (`@victim`), `order` (no reply/mention, so the order heuristic must find the target). Session label 1 = `repeated_targeting` or `pile_on`. Instagram sessions: `download.py` has a manual entry; the loader is added when the file is obtained.

Phase 4 exit: session-level F1 ≥ 0.70 or, with the synthetic set, a written analysis of failure modes.

## Later (not v1)

A learned session model (GRU/transformer over message embeddings + author features) replaces step 4–5 behind the same interface once labelled session data exists.
