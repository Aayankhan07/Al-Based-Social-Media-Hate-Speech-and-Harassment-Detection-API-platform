# 09 — Policy, human review and model governance

## Policy engine (`apps/api/moderation_api/policy.py`)

Pure function: `decide(label, scores, target_groups) -> PolicyDecision(policy_category, severity, recommended_action, needs_review)`.

### Policy category

| label | condition | policy_category |
| --- | --- | --- |
| hate | text matches threat lexicon (`kill`, `die`, `maar do`, `qatal`…) | `threat` |
| hate | otherwise, target_groups non-empty | `dehumanisation` if score ≥ 0.85 else `slur` |
| hate | target_groups empty | `slur` |
| harassment | threat lexicon match | `threat` |
| harassment | otherwise | `targeted_abuse` |
| offensive | — | `profanity` |
| neutral or offensive | implicit-threat or direct-threat phrase match (`threat_implicit.txt`, `threat_direct.txt`) | `threat` (severity `medium`, action `escalate`, needs_review) <!-- added during Phase 2; changed during Phase 2: final review — offensive + implicit threat was allowed --> |
| neutral | otherwise | `none` |

Threat lexicon: `apps/api/moderation_api/lexicons/threat.txt` (en, ur, ur-Latn), one term per line, matched on normalised text as whole words, case-insensitive; the terms are normalised the same way. Implicit-threat phrases (`lexicons/threat_implicit.txt`: "i know where you live", "dekh lunga", …) count as a threat match for hate and harassment and route a neutral or offensive text to review. Direct threats (`lexicons/threat_direct.txt`: "i will kill you", "jaan se maar dunga", "جان سے مار دوں گا", …) work the same way; they are full phrases that say who will do it or to whom, because single words such as "kill" also appear in news and everyday talk. In every lexicon `a|b` accepts either word. <!-- added after Phase 7: the model called "main tumhe jaan se maar dunga" neutral at 0.99 and `threat.txt` alone does not override a neutral label --> <!-- added during Phase 2: substring matching read "skill" as "kill" and "diet" as "die"; the Phase 1 smoke test showed "I know where you live, watch yourself…" classified neutral. -->

<!-- added after Phase 7: image quality -->
**Images** use `decide_image`, which applies the rules on this page and then two more:

- `slur` needs a whole-word match in `lexicons/slur.txt` (starter list, to be reviewed by the labelling team); without one the category is `unspecified`.
- `remove` is kept only when the text model's own label for the words in the image is not `neutral`. Otherwise (it disagrees, or there are no words) the action is `escalate` and a person decides, because the image model alone is not reliable enough.

### Severity

| label | confidence | severity |
| --- | --- | --- |
| neutral | any | `none` |
| offensive | < 0.7 | `low` |
| offensive | ≥ 0.7 | `medium` |
| harassment | < 0.6 | `medium` |
| harassment | ≥ 0.6 | `high` |
| hate | < 0.6 | `medium` |
| hate | 0.6–0.85 | `high` |
| hate | ≥ 0.85 | `critical` |
| any | policy_category = threat | `critical` (neutral or offensive text with an implicit or direct threat phrase: `medium`) |

### Recommended action

| severity | action |
| --- | --- |
| none | `allow` |
| low | `allow` |
| medium | `flag` |
| high | `limit` |
| critical | `remove` |
| any, confidence between 0.4 and 0.6 and label ≠ neutral | `escalate` (overrides) |

### needs_review

True when: action is `escalate` or `remove`; or label ≠ neutral and confidence < 0.6; or the request was selected by sampling (1% of all requests, deterministic on request_id for reproducibility).

<!-- added after Phase 7: key rules and known images -->
## Per-key rules (`services/rules.py`)

A key's owner sets these in the console (Keys → Rules). They run after the policy engine and change only category, severity and action, in this order:

1. **Strictness.** `low`: a harmful label with confidence below 0.75 is allowed. `high`: content that would be allowed is flagged when its label is harmful or 1 − P(neutral) ≥ 0.25. `medium` changes nothing.
2. **Allowed words** (text endpoint only). When a flagged text contains one, the model runs again without the allowed words; if the rest would be allowed at the key's strictness, the action is `allow`. So allowing "gay" does not let "gay" hide an attack.
3. **Blocked words.** Text that would be allowed is flagged (category `custom_word`). An action is never lowered, and a blocked word wins over an allowed one.

Words match as whole words on normalised text, case-insensitive. These rules never hide a threat: policy category `threat`, or any harmful label with a word from the threat lexicons (so allowing "kill" does not lift "i will kill you"; allowed words are not used at all on a text with such a word). A request still goes to review when the model's confidence is below 0.6. For threads, strictness and blocked words apply to each message and to the thread.

Effect of strictness on the text model `text-xlmr-2026.12.13-f23d`, dev split, at most 500 texts per dataset (n = 2,716):

| strictness | harmful texts flagged | harmless texts flagged |
| --- | --- | --- |
| low | 80.3% | 6.4% |
| medium | 94.3% | 14.8% |
| high | 97.0% | 22.7% |

These count a harmful label as flagged at `medium`; mild offensive texts (confidence < 0.7) are labelled but their action is `allow`. The sample takes equal numbers per dataset, so it has far more harmful texts than real traffic.

## Known images (`services/image_match.py`)

A reviewer's **harmful** verdict on an image without a caption is stored by hash and shared by all keys.

- **The same file** gets that verdict at once, without the model: `model_version` is `image-match-v1`, `explanation.method` is `known_image`, `ocr_text` is empty, and it does not return to the queue. Per-key rules do not apply to it.
- **Not stored:** `neutral` verdicts, and images whose words the reviewer could not see (no readable text, or `store_inputs` off), because the review page shows the words and not the picture; and threats, which are escalated every time. Showing the picture to reviewers would need image storage, which does not exist yet.
- **A look-alike** (256-bit difference hash within 7 bits) of an image reviewed as harmful goes to a person: the model runs, and `allow` or `flag` becomes `escalate`. It is never decided automatically. Measured on 5,000 Hateful Memes images: this distance finds 93% of resized or re-compressed copies, but it also matched 55 pairs of other memes, 36 with different words and 19 with the opposite label. Plain pictures (one colour, a little text on white) and pictures over 16 megapixels are not compared.
- A different verdict on the same file, from a second review or another upload, removes the stored one. Skipped items store nothing.

## Review queue

Tables: `review_items` (03). Console page `/review` (10) lists pending items for users with role `reviewer`.

Reviewer actions per item: **Agree** (status `agreed`, final = model output), **Overturn** (choose label + targets, status `overturned`), **Skip**. Every 10th item is also shown to a second reviewer (`second_reviewer_id`) to measure agreement; Cohen's κ shown on the review dashboard.

Feedback from `/v1/feedback` creates a review item with reason `feedback`; the reviewer decides whether the developer's correction stands.

<!-- added during Phase 3 -->
- Second review: when the first decision is made, the item is selected for a second review if `sha256(item id) mod 10 = 0` (about every 10th item, reproducible) and `needs_second_review` is set. It then appears first in the queue of every *other* reviewer; the second reviewer sees the input and the model decision but not the first reviewer's decision. Their label goes to `second_label`; κ is Cohen's kappa between `final_label` and `second_label` over all items that have both. A skipped second review drops the item from the sample.
- Skip on a first review sets `status = skipped`; the item leaves the queue.
- Roles are ranked `admin` ⊃ `reviewer` ⊃ `developer`; `python -m moderation_api.cli set-role --id <uid> --role reviewer` grants a role.
- Retrain counter ("new reviewed items"): `agreed`/`overturned` text items whose input is stored, reviewed after the newest `text` row in `model_versions`.

## Retraining loop

`ml/moderation_ml/data/export_review.py` exports `agreed` + `overturned` items (with `input_text`, only from keys with `store_inputs=true`) into `data/processed/review_<date>.jsonl` with `dataset = "review"`. These join the training set in the next `finetune_xlmr.py` run with weight 2.0 for overturned items.

<!-- added during Phase 3 -->
Actual path: `ml/moderation_ml/data/export_review.py` (`python -m moderation_ml.data.export_review`, needs `DATABASE_URL`). Each run exports only items not in an earlier `review_*.jsonl`, text requests only, languages `en|ur|ur-Latn`, skipping texts that duplicate a dev/test record; every record has `split = "train"` and `source_label` = review status, from which `finetune_xlmr.py` derives the 2.0 weight for overturned items. The manifest `ml/data/manifests/review_<date>.sha256` is committed (ids, labels and splits only). Export within 30 days of review: the purge removes inputs after that.

Trigger: manual, when ≥ 300 new reviewed items exist (counter on the review dashboard).

## Model versioning and promotion

States: `candidate → shadow → active → retired`.

1. `ml/export/register.py` registers a candidate with metrics and artifact URI.
2. Promotion to `shadow` (admin action in console or `python -m moderation_api.cli promote <version> shadow`): the API loads the shadow model alongside the active one; every live request is also scored by the shadow model asynchronously and stored in `shadow_predictions`.
<!-- added during Phase 3 -->
The shadow model is configured at deploy time, not loaded by the database change: `SHADOW_TEXT_DETECTOR=onnx` and `SHADOW_TEXT_MODEL_PATH` (artifact folder `text-shadow/` in `HF_MODEL_REPO`) load it at start next to the active text model. Promote the version to `shadow` first, then set the variables and restart. Each live text request is scored by it in a background task after the response; failures are logged and dropped. Only the text detector has a shadow in Phase 3. The shadow adds one model call per request on the same CPU, so watch p95 latency while it runs.
3. Shadow report (`/admin/models/<version>` in console): agreement rate with active, label distribution shift, latency, and accuracy on review items decided during the shadow window.
4. Promotion to `active` requires: ≥ 1,000 shadow predictions, agreement ≥ 85% or an explicit override note, no metric in `metrics.json` worse than the active version by more than 2 points, robustness and bias suites within thresholds.
5. Previous active → `retired`; rollback = promote the retired version back to active (artifacts are kept).

<!-- added during Phase 3 -->
Allowed transitions (enforced by `services/governance.py`, used by both the console and the CLI; every change writes `model.status_changed` to the audit log):

| from | to | rule |
| --- | --- | --- |
| candidate | shadow | at most one shadow per detector |
| candidate | active | only when the detector has no active version (bootstrap) |
| shadow | active | ≥ 1,000 shadow predictions; agreement with the live label ≥ 85% or an override note; every `macro_f1` under `overall`, `per_language`, `per_dataset` of the active version's metrics no more than 0.02 above the candidate's (missing = worse); for `text`, `robustness.passed` and `bias.templates.passed` true |
| retired | active | only a version that was active before (rollback; no gates) |
| candidate, shadow | retired | always |
| active | retired | refused: promote another version instead |

Shadow report fields: `n_predictions`, `agreement`, `label_distribution` (shadow vs live label), `latency_ms` (shadow model p50/p95 vs whole live request p50/p95), `review` (accuracy of shadow and live labels on items reviewed `agreed`/`overturned`).

The API enforces `ENFORCE_ACTIVE_VERSION=true` in production: it refuses to start if the loaded artifact's `version.txt` is not the `active` row.

## Audit log

Every state change in `model_versions`, every review decision and every key revocation is written to `audit_log(id, actor_id, action, subject, detail jsonb, created_at)` (added in the Phase 3 migration).

<!-- added during Phase 7 -->
Also `model.metrics_attached` (the `attach-metrics` CLI; `detail` holds the key and the SHA-256 of the attached file).
