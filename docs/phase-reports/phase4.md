# Phase 4 report — Thread detection

Plan: `docs/superpowers/plans/2026-12-10-phase4-thread-detection.md`. Spec: `docs/spec/06-thread-detector.md`.

## What shipped

- `POST /v1/moderate/thread`: 2–200 messages, per-message decisions, and a thread decision with `harassment_score`, `pattern`, `offenders`, `targets` and `edges` (Tasks 1–4).
- `ThreadV1Detector` (`THREAD_DETECTOR=v1|stub|none`): the rule-based v1 detector from spec 06, reusing the registered text detector in batches of 32. `model_version` = `thread-v1+<text version>`.
- A synthetic labelled-session generator and a thread evaluation (Tasks 5–6).
- A console playground Thread tab with an abuse graph (who targeted whom; Tasks 8–9). Playwright covers it.
- `infra/k6/thread.js` for 50-message latency against a deployed API (Task 10).

## Dataset (synthetic only)

The Instagram cyberbullying session dataset has **not** been obtained (it needs a request to its authors), so the evaluation is **synthetic only**.

- 1,200 sessions built from the **test splits** of the processed datasets (Davidson, HateXplain, Jigsaw, RUHSOLD, Urdu abusive, HS-Urdu), with messages ≤ 280 characters.
- 400 sessions per language (`en`, `ur`, `ur-Latn`). No language was skipped.
- 300 sessions per pattern (`none`, `single_incident`, `repeated_targeting`, `pile_on`). The structures are `reply` 408, `mention` 396 and `order` 396.
- 6–30 messages per session (mean 18.1).
- Manifest `ml/data/manifests/synthetic_threads.sha256`: `d73b9675669f…1721e2` (1,200 sessions).
- The per-language pool sizes printed by the generator were not recorded.
- Positives are `repeated_targeting` and `pile_on`. `single_incident` and `none` are negatives (Decision 10).

**Evaluated sample.** The full 1,200 sessions (21,715 messages) take hours on the laptop CPU. The evaluation therefore ran on a stratified sample: 25 sessions per pattern × language, which is 300 sessions and 5,431 messages, seed `20261205`. The file is `data/processed/threads/synthetic_sample300.jsonl` (git-ignored).

## Metrics (Task 7)

Text model `text-xlmr-2026.12.09-09a2` (ONNX, `model.onnx`), laptop CPU. Session positive = `harassment_score ≥ 0.5`.

| slice | n | precision | recall | F1 |
| --- | --- | --- | --- | --- |
| **overall** | 300 | 0.577 | 0.900 | **0.703** |
| en | 100 | 0.702 | 0.800 | 0.748 |
| ur | 100 | 0.526 | 1.000 | 0.690 |
| ur-Latn | 100 | 0.549 | 0.900 | 0.682 |
| structure `reply` | 98 | 0.642 | 0.929 | 0.759 |
| structure `mention` | 93 | 0.534 | 0.907 | 0.672 |
| structure `order` | 109 | 0.550 | 0.863 | 0.672 |

Flagged rate per true pattern:
- `none` 0.49
- `single_incident` 0.83
- `repeated_targeting` 0.89
- `pile_on` 0.91

Pattern confusion (rows are true, columns are predicted):

| true \ predicted | none | single_incident | repeated_targeting | pile_on |
| --- | --- | --- | --- | --- |
| none | 36 | 36 | 3 | 0 |
| single_incident | 5 | 60 | 1 | 9 |
| repeated_targeting | 7 | 18 | 46 | 4 |
| pile_on | 0 | 20 | 0 | 55 |

Attribution:
- Offender precision@1 is **0.80**.
- Offender coverage is 1.00.
- Target accuracy is 0.77.

**Gate: session-level F1 ≥ 0.70: met (0.703)**, by a narrow margin and on a 300-session sample. The failure analysis below explains the weak spots.

## Failure analysis

These are counts per failure reason, from `data/eval/thread/failures.jsonl`, which holds ids and numbers only:

| reason | count |
| --- | --- |
| `single_strong_message` | 62 |
| `neutral_messages_flagged` | 37 |
| `pattern_rule_not_met` | 6 |
| `text_model_missed_attacks` | 6 |
| `below_threshold` | 3 |

- **`single_strong_message` (62), the main source of false positives.** A session with one strong hateful or harassing message scores `0.9 × 0.7 = 0.63`, through the `single_incident` multiplier in spec 06. That is above the 0.5 session threshold. So `single_incident` sessions, which are negatives by Decision 10, are flagged at 0.83. The cause is the spec constants, not a bug; per the plan, the constants were not changed to raise F1. Raising the threshold for `single_incident`, or the 0.7 multiplier, is a spec decision for the owner.
- **`neutral_messages_flagged` (37).** In `none` sessions, the text model labels some neutral messages as hate or harassment. Those sessions become `single_incident`: 36 of the 75 `none` sessions did. This is per-message precision of the Phase 1 text model on short test-split comments. The Phase 2 retrain (identity false positives) should reduce it, and it is worst for Urdu (precision 0.53).
- **`target_misresolved` under the `order` structure.** With no reply or mention, each message "targets" the previous author. In a pile-on, each attacker then targets the previous attacker, and the edges spread out. That explains why `order` F1 (0.67) is below `reply` (0.76), and why 20 `pile_on` sessions came out as `single_incident`.
- **`pattern_rule_not_met` (6).** Mild attacks score offensive, and the offensive weight is `0.5 × p`, so the mean edge severity stays below the 0.5 that `repeated_targeting` needs.
- **`text_model_missed_attacks` (6) and `below_threshold` (3).** The text model missed attack messages, so the needed edge count was never reached.

**Why synthetic numbers overstate real-world performance:**
- The messages are independent comments stitched into a thread, with no real conversational context.
- The attack texts come from labelled abusive datasets, so they are clearer than real-world harassment.
- Real pile-ons mix sarcasm, quotes and replies that the `order` fallback misreads.

## Latency

The gate is p95 < 1.5 s for a 50-message thread.

| where | p50 | p95 | notes |
| --- | --- | --- | --- |
| laptop CPU (Task 7), 30 threads of 50 | 5,706 ms | 8,237 ms | measured while a CLIP training job shared the CPU; a re-run on an idle CPU is pending |
| HF Space, k6 (Task 10 Step 4) | pending | pending | owner: needs deploy and API key |

**Gate: not met on the laptop.** Each 50-message thread is two batches of 32 through XLM-R on CPU. On the Phase 1 HF Space a single text request was already CPU-bound. Options to try, in order:
1. `ONNX_THREADS` 2 vs 4 on the Space.
2. The int8 model file.
3. A GPU or bigger CPU tier (Phase 6 operations).

## Instagram sessions

Not obtained. `download.py` has a manual entry. The loader will be written once the authors' file and its columns are known.

## Known gaps

- The evaluation is synthetic-only and on a 300-session sample.
- Latency is not met on the laptop CPU, and the Space has not been measured (owner).
- Not done yet (owner): deploy (`THREAD_DETECTOR=v1` on the Space), the smoke test, and k6.
- Deferred minor findings from the task reviews are listed in the SDD ledger, for example:
  - whitespace-only `text` or `author_id` is accepted;
  - the latency threads are stitched from unrelated sessions.
