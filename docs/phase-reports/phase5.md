# Phase 5 report: images and memes

Working record of Phase 5 results. Every value below is either copied from a produced `metrics.json`, bench output or k6 summary, or marked **pending**. No numbers are estimated. Artifacts (model weights, datasets, raw images) are not committed.

Plan: `docs/superpowers/plans/2026-12-10-phase5-images-memes.md`. Spec: `docs/spec/07-image-detector.md`.

Status: **in progress**. Code for the k6 script and this report skeleton is in place. Deploy, smoke test, latency measurement and the exit check are pending.

## Summary

- Pending: one-paragraph outcome once the metrics, latency and smoke test are in.

## Data

| dataset | split | records | source | status |
| --- | --- | --- | --- | --- |
| Hateful Memes | dev-seen | pending | owner download | pending owner download |
| own_memes | labelled (en / ur / ur-Latn) | pending | project labelling | pending labelling |

Inter-annotator agreement (Cohen's κ per label, `own_memes`): pending labelling.

## Model

- Fusion weight α: pending training run (Task 7).
- Model version: pending training run (Task 7).
- Artifact layout: `config.json` keys `dim, hidden, alpha, labels, ocr_langs, ocr_max_side, clip_size, n_train`. Values pending training run.

## Metrics

| dataset | split | AUROC | macro-F1 | accuracy |
| --- | --- | --- | --- | --- |
| Hateful Memes | dev-seen | pending | pending | pending |
| own_memes | pending | pending | pending | pending |

Exit target: AUROC ≥ 0.75 on Hateful Memes dev-seen.

## Urdu OCR word accuracy

- Urdu (en + ur OCR languages): pending.

## Latency

Local bench (Task 11, CPU):

| metric | p50 | p95 |
| --- | --- | --- |
| `/v1/moderate/image` server-side `latency_ms` | pending | pending |

k6 on the Space (`infra/k6/image.js`, `ITERATIONS` pending, IMAGES pending):

| metric | p50 | p95 | error rate |
| --- | --- | --- | --- |
| `/v1/moderate/image` | pending | pending | pending |

Exit target: p95 < 2 s on CPU. If not met, the documented fallbacks are, in order: `ocr_max_side` 768 in `config.json`, `ONNX_THREADS` / torch threads = 2, then document the miss.

## Smoke test

Playground Image tab on the deployed console, three images:

| image | label | OCR text quality | regions shown | latency |
| --- | --- | --- | --- | --- |
| neutral photo | pending | n/a | pending | pending |
| English meme | pending | pending | pending | pending |
| Urdu-script meme | pending | pending | pending | pending |

Space health check (`/health` shows `"image": "ok"`): pending deploy.

## Known gaps

- MultiBully-Ex is deferred. A spec note records the decision (spec 07, datasets).
- Docker image builds with `WITH_IMAGE=1` have not yet been run.
- Transformers version differs: `ml/` uses 4.57, the API venv uses 5.27. The exported artifacts must be verified to load in the API venv before the exit check is claimed.

## Exit checklist

Copied from `docs/spec/14-roadmap-gates.md` (Phase 5):

- [ ] `/v1/moderate/image` live with OCR (en + ur), CLIP fusion, spans + regions.
- [ ] AUROC ≥ 0.75 on Hateful Memes dev; `own_memes` (300–500) labelled and reported; p95 < 2 s.
- [ ] Playground image tab with region overlay.
