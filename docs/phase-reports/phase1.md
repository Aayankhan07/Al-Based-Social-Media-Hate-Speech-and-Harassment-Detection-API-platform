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

Model `text-xlmr-2026.12.09-09a2`: `xlm-roberta-base` fine-tuned on Kaggle (Tesla T4, fp16) with `ml/notebooks/train_kaggle.ipynb` on the `train` split of all six datasets (n = 176,135), 2 epochs, batch 32, max length 128, about 26 minutes per epoch. Dev macro-F1 per epoch: 0.781, 0.787 (the run reproduced 0.7808 → 0.7872 on a first, lost session). Exported to ONNX opset 18 with the dynamo exporter, int8 dynamic quantisation. Artifacts: private Hugging Face model repo `Aynkhn/moderation-artifacts` (`text/`, `langid/`); training checkpoint: `Aynkhn/moderation-xlmr-checkpoint`.

Held-out `test` split (n = 22,029), int8 model:

| language | n | macro-F1 | baseline | target | per class F1 |
| --- | --- | --- | --- | --- | --- |
| en | 20,305 | **0.772** | 0.725 | 0.75 (met) | hate 0.69, offensive 0.76, harassment 0.67, neutral 0.97 |
| ur | 1,002 | **0.858** | 0.857 | 0.70 (met) | hate 0.85, offensive 0.88, neutral 0.84 |
| ur-Latn | 722 | **0.774** | 0.757 | 0.65 (met) | hate 0.73, offensive 0.72, neutral 0.87 |

Per dataset: davidson 0.571, hatexplain 0.487, jigsaw 0.673, ruhsold 0.774, urdu_abusive 0.622, hs_urdu 0.811. Overall macro-F1 0.786, accuracy 0.905. int8 vs fp32 macro-F1: 0.786 vs 0.781 (no quantisation regression). Single-text latency on Kaggle's CPU: p50 26 ms, p95 47 ms.

Not yet reported: the `own` dataset (not collected), so the exit criterion's "`own` reported" part is open. Urdu has no `harassment` examples in any source, so that class is only measured for English.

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

## Load test on the deployed API (2026-12-10)

`infra/k6/text.js` (ramp to 50 VUs, hold 3 min) from a home connection in Karachi against the Hugging Face Space (CPU basic, 2 vCPU), with `text-xlmr-2026.12.09-09a2`, deferred explanations, and Postgres on Supabase free. Raw summary: `infra/k6/results/2026-12-10-hf-space-cpu-basic/text.json`. Server-side numbers are `requests.latency_ms` for the same window.

| measurement | p50 | p95 | throughput |
| --- | --- | --- | --- |
| client round trip (k6) | 5,786 ms | 7,881 ms | 8.1 req/s, 0 % errors, 2,193 requests |
| detector time inside the API (`latency_ms`) | 46 ms | 191 ms | — |
| idle, one request: `/health` / `/v1/moderate/text` | ~0.8–1.0 s / ~1.9 s | — | — |

What this says:

- **Target not met: 8 req/s and p95 7.9 s against 50 req/s and 300 ms.** The model is not the bottleneck (p95 191 ms while loaded, with 192 deferred explanations computed during the run).
- **The database is far from the API.** Even idle, a moderation request takes about 1 s longer than `/health`. The Supabase project resolves to an AWS ap-southeast-1 address; the Space very likely runs in the US. Each request makes about four database round trips (pre-ping, key lookup, insert, commit), and SQLAlchemy's default pool (15 connections) caps throughput at roughly 15 connections ÷ ~1.8 s ≈ 8 req/s, which matches the run.
- **The client is also far away.** `/health` alone costs 0.8–1.0 s from Karachi (0.2 s connect, 0.4 s TLS, then the HF proxy); k6 reuses connections, so this matters less under load than for single calls.
- Fix candidates (not done yet): put the database in the same region as the API (a new Supabase project in a US region, or a Space region near Supabase), cache key lookups for a few seconds, write the request log after the response, and size the pool for the expected concurrency. Re-run k6 from a machine near the API so client distance is not measured.

### Second run after fewer database round trips (2026-12-10)

Commit `129c711`: API keys cached for 30 s, no pool pre-ping, pool 10 + 5 overflow (Supabase's session pooler allows about 15 connections per client). A request now makes two database round trips (insert, commit). Raw summary: `infra/k6/results/2026-12-10-hf-space-cpu-basic/text-after-key-cache.json`.

| measurement | before | after |
| --- | --- | --- |
| idle `/v1/moderate/text` minus `/health` | ~1.05 s | ~0.65 s |
| k6 throughput | 8.1 req/s | 11.9 req/s |
| k6 round trip p50 / p95 | 5,786 / 7,881 ms | 3,494 / 6,096 ms |
| detector time (`latency_ms`) p50 / p95 | 46 / 191 ms | 700 / 2,409 ms |
| errors | 0 % | 0 % |

The database is no longer the only limit: with more requests getting through, the 2 vCPUs are now busy, and the detector time rose from 46 ms to 700 ms (p50). Deferred occlusion explanations share those CPUs: each flagged text runs up to 32 extra model passes, and about a third of `samples.txt` is flagged, so explanations probably cost several times more CPU than the moderation itself. Next levers: cap or shed explanation work under load (fewer variants, a queue limit, or explanations only on request), and the same-region database.

A first k6 run on SQLite crashed: file-backed SQLite shared one connection across threads (`StaticPool`). Fixed in `apps/api/moderation_api/db/session.py`; production uses Postgres and was not affected.

## API smoke test on the trained model (laptop, 2026-12-09)

`TEXT_DETECTOR=onnx` with `text-xlmr-2026.12.09-09a2`, `LANGID_DETECTOR=charngram`, `TEXT_EXPLANATIONS=deferred`, uvicorn on the i3-6100 laptop. Seven hand-written texts:

| text | label (confidence) | language | explanation |
| --- | --- | --- | --- |
| "Thanks for the great video, very helpful explanation." | neutral (1.00) | en | none |
| "You are a complete idiot and nobody wants you here." | harassment (0.98) | en | "idiot" 1.00 |
| "I know where you live, watch yourself or you will regret it." | **neutral (0.86), missed threat** | en | none |
| "tum bohat bewakoof ho, chup kar jao" | offensive (0.55), escalated | ur-Latn | "bewakoof" 1.00, "tum" 0.44 |
| "kal ka match bohat zabardast tha" | neutral (0.99) | ur-Latn | none |
| "تم بہت بیوقوف ہو، چپ ہو جاؤ" | **neutral (0.99), missed insult** | ur | none |
| "آج موسم بہت اچھا ہے" | neutral (1.00) | ur | none |

Request latency 34–54 ms after the first (153 ms, warm-up); deferred explanations ready within 1–2 s. Language detection correct for all seven.

Findings for Phase 2:

1. **Implicit threats are missed.** The threat lexicon only upgrades severity when the model already flags the text, so it cannot catch a threat the model calls neutral.
2. **Urdu-script recall is weak** for everyday insults; Urdu data is about 10,000 texts from two sources.
3. **Target groups on harassment are unreliable** (a plain insult got gender, sexual_orientation, other). The target head trains only on HateXplain rows (`has_targets`), never on harassment without a target. Candidate fix: report targets only for `hate`, or train the head on Jigsaw harassment rows as "no target".
