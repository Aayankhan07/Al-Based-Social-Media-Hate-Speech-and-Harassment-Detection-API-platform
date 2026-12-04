# Phase 1 report — text core

Working record of Phase 1 results. Numbers are copied from `metrics.json` files produced by `ml/moderation_ml/eval/evaluate.py`; artifacts themselves are not committed.

## Data available

| dataset | language | records after dedupe | manifest |
| --- | --- | --- | --- |
| davidson | en | 24,511 | `ml/data/manifests/davidson.sha256` |
| hatexplain | en | 19,192 | `ml/data/manifests/hatexplain.sha256` |
| jigsaw | en | not downloaded (needs Kaggle credentials) | — |
| hocurdu | ur | not downloaded (manual step) | — |
| ruold | ur-Latn | not downloaded (manual step) | — |
| own | en/ur/ur-Latn | not collected (needs ethics approval, YouTube API key, annotators) | — |

Neither available dataset has `harassment` examples, so every model trained on them is effectively three-class until Jigsaw or `own` data arrives.

## Baseline (TF-IDF word 1–2 + char 2–5, logistic regression)

Trained on the `train` split of davidson + hatexplain (n = 34,962); evaluated on `test` (n = 4,372). Date: 2026-12-05.

| slice | macro-F1 | notes |
| --- | --- | --- |
| en (overall) | 0.758 | accuracy 0.785 |
| davidson | 0.694 | |
| hatexplain | 0.633 | |
| ur | — | no data yet |
| ur-Latn | — | no data yet |

Per class (overall): hate F1 0.681 (p 0.640, r 0.727), offensive F1 0.835, neutral F1 0.757, harassment — (no examples).

Latency (single text, CPU, Python): p50 2.0 ms, p95 5.1 ms.

Macro-F1 averages over the labels present in each slice (see `evaluate.py`).
