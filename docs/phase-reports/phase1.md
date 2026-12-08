# Phase 1 report — text core

Working record of Phase 1 results. Numbers are copied from `metrics.json` files produced by `ml/moderation_ml/eval/evaluate.py`; artifacts themselves are not committed.

## Data available

| dataset | language | records after dedupe | manifest |
| --- | --- | --- | --- |
| davidson | en | 24,511 | `ml/data/manifests/davidson.sha256` |
| hatexplain | en | 19,192 | `ml/data/manifests/hatexplain.sha256` |
| jigsaw | en | 159,290 | `ml/data/manifests/jigsaw.sha256` |
| ruhsold | ur-Latn | 7,200 | `ml/data/manifests/ruhsold.sha256` |
| urdu_abusive (Akhter et al. 2020) | ur | 2,168 | `ml/data/manifests/urdu_abusive.sha256` |
| hs_urdu (HateInsights, PeerJ 2024) | ur | 7,815 | `ml/data/manifests/hs_urdu.sha256` |
| hocurdu | ur | not public; request from the authors | — |
| ruold | ur-Latn | public release not confirmed | — |
| own | en/ur/ur-Latn | not collected (needs ethics approval, YouTube API key, annotators) | — |

`harassment` examples come only from Jigsaw (English). Roman Urdu and Urdu sets have no harassment class. `hs_urdu` has no licence in its repository; used for research with citation (project decision 2026-12-05). Processed data is mirrored privately at the Hugging Face dataset `Aynkhn/moderation-data` for Colab training.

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

### Baseline on all six datasets (2026-12-08)

Trained on `train` of davidson, hatexplain, jigsaw, ruhsold, urdu_abusive, hs_urdu (n = 176,135); evaluated on `test` (n = 22,029).

| language | n | macro-F1 | target | per class F1 |
| --- | --- | --- | --- | --- |
| en | 20,305 | 0.725 | 0.75 (not met) | hate 0.61, offensive 0.72, harassment 0.61, neutral 0.96 |
| ur | 1,002 | 0.857 | 0.70 (met) | hate 0.85, offensive 0.89, neutral 0.83 |
| ur-Latn | 722 | 0.757 | 0.65 (met) | hate 0.66, offensive 0.77, neutral 0.85 |

Per dataset: davidson 0.503, hatexplain 0.452, jigsaw 0.580, ruhsold 0.757, urdu_abusive 0.625, hs_urdu 0.808. Overall macro-F1 0.746, accuracy 0.886. English fell from 0.758 (two datasets) because Jigsaw adds the harder `harassment` class. Latency (single text, CPU) p50 1.9 ms, p95 2.7 ms.

## Language identification

`moderation_ml.train.langid_train` (char 1–4-gram TF-IDF + logistic regression), trained on the `train` split of all six datasets: **three-way test accuracy 0.9973** (target ≥ 0.97). Caveat: every dataset here is a single language, so the model can partly learn dataset style rather than language; the `own` comments (mixed, code-switched) will be the honest check.

## XLM-R

Fine-tuning, ONNX export, int8 quantisation and the API's `OnnxTextDetector` are implemented and tested end to end on a tiny model (`hf-internal-testing/tiny-xlm-roberta`). The real `xlm-roberta-base` run needs a GPU (Colab or Kaggle, see `ml/notebooks/train_colab.md`) and has not been done; there are no XLM-R accuracy numbers yet.

## Plan deviations (with reasons)

| plan said | done instead | why |
| --- | --- | --- |
| `optimum[onnxruntime]` dependency | removed; `torch.onnx.export` + `onnxruntime.quantization` | unused by the plan's code; its `transformers` pin made pip backtrack through every release |
| `load_dataset("hatexplain")` | `Hate-speech-CNERG/hatexplain` | the bare id no longer resolves on the Hub |
| tiny test model `tiny-random-xlm-roberta` | `tiny-xlm-roberta` | the former ships a tokenizer only, no weights |
| macro-F1 over all four labels per slice | over labels present in the slice | a slice without `harassment` was scored 0 on that class (test expected 1.0) |
| toy langid test with one sentence per language | ten varied sentences per language | no char n-gram model generalises from one template |
| Next.js 15 | Next.js 16.5 (current `create-next-app`) | latest stable at scaffold time |
| console route `/__test/session` | `/e2e/session` | Next treats `_`-prefixed folders as private; the route could not exist |
| `mergeSpans` overlap test expects `[0.4, 0.9, 0.9]` | `[0.4, 0.9]` (texts `a`, `bcd`) | the plan's implementation merges equal-weight neighbours |
| export writes `model.onnx` only | also `model.onnx.data` beside the fp32 graph | the torch ≥ 2.9 exporter stores weights as ONNX external data |

## Latency and load (laptop, latency-only model)

There is no trained XLM-R yet, so these runs use `xlm-roberta-base` exported to int8 ONNX with **untrained classification heads**. Latency depends on the architecture, not the weights, so the numbers are real for the serving stack; the predictions are not. Raw k6 summaries: `infra/k6/results/2026-12-05-i3-6100-latencyonly/`.

Machine: Intel Core i3-6100 (2 cores, 4 threads), Windows 10, one uvicorn worker, SQLite. Model 278 MB int8.

| measurement | p50 | p95 | throughput |
| --- | --- | --- | --- |
| one request at a time, detector only, `ONNX_THREADS=2` | 69 ms | 133 ms | — |
| occlusion explanation alone (up to 32 masked variants, one batch) | 1,704 ms | max 4,292 ms | — |
| k6, 50 VUs, `ONNX_THREADS=2`, all neutral (no occlusion) | 2,239 ms | 3,878 ms | 18.9 req/s, 0 % errors |
| k6, 50 VUs, `ONNX_THREADS=4`, all neutral | 2,597 ms | 3,465 ms | 17.6 req/s, 0 % errors |

What this says:

- **The 50 req/s, p95 < 300 ms target is not met on this laptop.** It saturates at about 19 req/s; at 50 concurrent users the extra latency is queueing. More ONNX threads do not help (the CPU is already full). The plan's fallback is a 2-vCPU container measurement; that has not been run.
- **Occlusion is the bigger problem.** With the untrained heads every prediction was `neutral`, so occlusion never ran during k6. A real model flags part of the traffic, and each flagged text costs about 1.7 s of occlusion on this CPU. The plan's mitigations (4 threads, `max_len` 128, skip occlusion below 0.6 confidence) cannot close a 6× gap. Options to decide on: fewer occluded words, one shorter `max_len` for variants, moving explanations off the request path, or a cheaper attribution method.

A first k6 run on SQLite crashed: file-backed SQLite shared one connection across threads (`StaticPool`). Fixed in `apps/api/moderation_api/db/session.py`; production uses Postgres and was not affected.
