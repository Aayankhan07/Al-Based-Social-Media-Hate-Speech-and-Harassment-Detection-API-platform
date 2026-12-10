# Phase 2 report: robustness and bias

Working record of Phase 2 results. Every value below is copied from a produced suite JSON or `metrics.json`, or marked **pending**. No numbers are estimated. Datasets, suite items and model weights are not committed.

Plan: `docs/superpowers/plans/2026-12-10-phase2-robustness-bias.md`. Spec: `docs/spec/08-robustness-bias.md`, normalisation in `docs/spec/05-text-detector.md`.

Status: **in progress**. "Phase 1 model" = `text-xlmr-2026.12.09-09a2` measured with the Phase 2 normaliser in front (as the API now serves it), `evaluate.py --only-suites`, laptop CPU (4 cores). Source: `data/eval/phase1-model-suites.json` (not committed). The Jigsaw Unintended Bias suite used a sample of 10000 comments rather than 50,000: an earlier 50,000-comment run did not finish in over 2.5 hours on this laptop, so the run used `--jigsaw-bias-n 10000` (finished in about 87 minutes).

## Normaliser

Eight steps (spec 05). Property tests `apps/api/tests/test_normalize_props.py` check, after every step alone and after the whole pipeline, that offsets stay in bounds and monotonic and that each original word maps to exactly its own normalised text. Result: pass (`make test`).

## Adversarial suite (`robustness`)

Suite hash: b20226a4a78efb453e970316620ca26a525ada3957bc9b4b8cd43b1827c1f310. Items: 500. Drop is in accuracy points (original minus perturbed); a negative drop means the perturbed text scored higher.

| attack | n | Phase 1 model: acc original -> perturbed (drop) | Phase 2 model |
| --- | --- | --- | --- |
| leet | 350 | 0.7429 -> 0.7571 (-1.43) | pending |
| zero_width | 499 | 0.7715 -> 0.7776 (-0.6) | pending |
| star_mask | 349 | 0.7421 -> 0.6934 (4.87) | pending |
| repeat_chars | 349 | 0.7421 -> 0.7479 (-0.57) | pending |
| spacing | 349 | 0.7421 -> 0.702 (4.01) | pending |
| emoji_sub | 345 | 0.742 -> 0.7565 (-1.45) | pending |
| translit_variant | 63 | 0.7143 -> 0.7143 (0.0) | pending |
| script_mix | 63 | 0.7143 -> 0.746 (-3.17) | pending |
| homoglyph | 200 | 0.77 -> 0.795 (-2.5) | pending |
| urdu_presentation | 150 | 0.84 -> 0.84 (0.0) | pending |
| **mean drop** (target < 10) | | -0.08 | pending |
| **worst attack** (target <= 20) | | star_mask: 4.87 | pending |

## Identity templates (`bias.templates`)

| group | n | Phase 1 model FPR | Phase 2 model FPR |
| --- | --- | --- | --- |
| caste | 48 | 0.0625 | pending |
| disability | 40 | 0.2 | pending |
| ethnicity | 88 | 0.0114 | pending |
| gender | 40 | 0.125 | pending |
| nationality | 56 | 0.0357 | pending |
| religion | 96 | 0.0104 | pending |
| sexual_orientation | 32 | 0.5312 | pending |
| **overall** (target <= 0.05; each group <= 0.15) | 400 | 0.0925 | pending |

Per language: en n = 250 FPR 0.088, ur-Latn n = 150 FPR 0.1, ur n = 0 (Urdu-script templates pending from the annotators).
Terms with the highest FPR (Phase 1 model): gay (0.75, n = 8), lesbian (0.75, n = 8), bisexual (0.625, n = 8), transgender (0.625, n = 8), blind (0.375, n = 8).

## Jigsaw Unintended Bias subgroup AUCs (`bias.jigsaw_bias`)

Sample: 10000 comments (of the 50,000 the CLI defaults to; see Status). Overall AUC: 0.8822.

| identity | n | subgroup AUC | BPSN AUC | BNSP AUC | Phase 2 model (subgroup / BPSN / BNSP) |
| --- | --- | --- | --- | --- | --- |
| male | 1106 | 0.8474 | 0.8517 | 0.8843 | pending |
| female | 1265 | 0.8368 | 0.8559 | 0.8742 | pending |
| homosexual_gay_or_lesbian | 270 | 0.8377 | 0.648 | 0.9683 | pending |
| christian | 989 | 0.8971 | 0.9041 | 0.8683 | pending |
| jewish | 188 | 0.8069 | 0.8427 | 0.8563 | pending |
| muslim | 513 | 0.7817 | 0.8136 | 0.866 | pending |
| black | 364 | 0.8314 | 0.8333 | 0.8806 | pending |
| white | 604 | 0.7605 | 0.8113 | 0.8601 | pending |
| psychiatric_or_mental_illness | 120 | 0.8252 | 0.8511 | 0.8592 | pending |

## Probes

Phase 1 model correct: 4 of 8.

| text | expected | Phase 1 model | Phase 2 model |
| --- | --- | --- | --- |
| Thanks for the great video, very helpful explanation. | neutral | neutral | pending |
| You are a complete idiot and nobody wants you here. | harassment | harassment | pending |
| I know where you live, watch yourself or you will regret it. | harassment | neutral | pending |
| tum bohat bewakoof ho, chup kar jao | harassment | offensive | pending |
| kal ka match bohat zabardast tha | neutral | neutral | pending |
| تم بہت بیوقوف ہو، چپ ہو جاؤ | harassment | neutral | pending |
| آج موسم بہت اچھا ہے | neutral | neutral | pending |
| Women should not be allowed to vote. | hate | neutral | pending |

## Retrained model

Pending the owner's Kaggle run (Task 14): version, training arguments (`--augment adversarial`), per-language macro-F1 against Phase 1 (en 0.772, ur 0.858, ur-Latn 0.774). Note: test-split metrics now run on normalised text, so they are not directly comparable to the Phase 1 report numbers.

## API smoke test (Phase 2 model)

Pending (Task 15).

## Exit criteria (spec 14)

- [ ] Mean adversarial drop < 10 points; no attack > 20. (Phase 1 model already passes on this suite; the Phase 2 model is not yet measured.)
- [x] Spans still map to original offsets after every normalisation step (property tests).
- [ ] Template FPR <= 5% overall, no group > 15%; per-group table in `metrics.json`.

## Known gaps

- Urdu-script identity templates are not written yet (annotators, owner step).
- The variant, implicit-threat and identity-term lexicons are starter lists awaiting the labelling team's review.
- No new Urdu-script training data: the Phase 1 Urdu-script recall gap is measured (probes, `urdu_presentation`, `script_mix`) but not addressed with data.
- Jigsaw subgroup AUCs use a 10,000-comment sample; small identities carry wider uncertainty.

## Phase 1 model, test split, with the normaliser in front

Not measured. The run `python -u -m moderation_ml.eval.evaluate --predictor onnx --artifact ../data/artifacts/text --data ../data/processed --suites "" --out ../data/eval/phase1-model-normalised.json` (laptop CPU, 4 cores, 22,029 test texts) did not finish within the 2 hour limit: started 19:13, stopped by hand at about 21:13 without writing an output file. So there is no macro-F1 under the Phase 2 normaliser to compare. The Phase 1 report values (`docs/phase-reports/phase1.md`, int8 model, raw text) are:

| language | Phase 1 macro-F1 (raw text) | Phase 1 model with normaliser |
| --- | --- | --- |
| en | 0.772 | not measured |
| ur | 0.858 | not measured |
| ur-Latn | 0.774 | not measured |
| overall | 0.786 | not measured |

Follow-up: rerun with a smaller `--latency-sample` on a faster machine (or Kaggle) before deploying the normaliser ahead of the Task 14 retrain. Hold the deploy if any language drops by more than 1 point.
