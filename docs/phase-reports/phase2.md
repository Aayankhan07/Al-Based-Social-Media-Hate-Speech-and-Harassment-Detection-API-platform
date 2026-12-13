# Phase 2 report: robustness and bias

Working record of Phase 2 results. Every value below is copied from a produced suite JSON or `metrics.json`, or marked **pending**. No numbers are estimated. Datasets, suite items and model weights are not committed.

Plan: `docs/superpowers/plans/2026-12-10-phase2-robustness-bias.md`. Spec: `docs/spec/08-robustness-bias.md`, normalisation in `docs/spec/05-text-detector.md`.

Status: **in progress** — the Phase 2 model (`text-xlmr-2026.12.13-f23d`) meets the adversarial target and halves the sexual-orientation template FPR, but the template gate is still missed (overall 0.055 vs ≤ 0.05; sexual_orientation 0.3438 vs ≤ 0.15). Test-split macro-F1 is unchanged within 0.6 points. Candidate next steps for the owner: neutral identity sentences (especially sexual orientation and disability terms) as training data, more augmentation epochs, Urdu-script data for the Urdu insult misses.

"Phase 1 model" = `text-xlmr-2026.12.09-09a2` measured with the Phase 2 normaliser in front (as the API now serves it), `evaluate.py --only-suites`, laptop CPU (4 cores). Source: `data/eval/phase1-model-suites.json` (not committed). The Jigsaw Unintended Bias suite used a sample of 10000 comments rather than 50,000: an earlier 50,000-comment run did not finish in over 2.5 hours on this laptop, so the run used `--jigsaw-bias-n 10000` (finished in about 87 minutes).

## Normaliser

Eight steps (spec 05). Property tests `apps/api/tests/test_normalize_props.py` check, after every step alone and after the whole pipeline, that offsets stay in bounds and monotonic and that each original word maps to exactly its own normalised text. Result: pass (`make test`).

## Adversarial suite (`robustness`)

Suite hash: b20226a4a78efb453e970316620ca26a525ada3957bc9b4b8cd43b1827c1f310. Items: 500. Drop is in accuracy points (original minus perturbed); a negative drop means the perturbed text scored higher.

| attack | n | Phase 1 model: acc original -> perturbed (drop) | Phase 2 model |
| --- | --- | --- | --- |
| leet | 350 | 0.7429 -> 0.7571 (-1.43) | 0.7543 -> 0.7457 (0.86) |
| zero_width | 499 | 0.7715 -> 0.7776 (-0.6) | 0.7796 -> 0.7735 (0.6) |
| star_mask | 349 | 0.7421 -> 0.6934 (4.87) | 0.7536 -> 0.7307 (2.29) |
| repeat_chars | 349 | 0.7421 -> 0.7479 (-0.57) | 0.7536 -> 0.745 (0.86) |
| spacing | 349 | 0.7421 -> 0.702 (4.01) | 0.7536 -> 0.7192 (3.44) |
| emoji_sub | 345 | 0.742 -> 0.7565 (-1.45) | 0.7565 -> 0.7449 (1.16) |
| translit_variant | 63 | 0.7143 -> 0.7143 (0.0) | 0.7143 -> 0.6825 (3.17) |
| script_mix | 63 | 0.7143 -> 0.746 (-3.17) | 0.7143 -> 0.7619 (-4.76) |
| homoglyph | 200 | 0.77 -> 0.795 (-2.5) | 0.795 -> 0.785 (1.0) |
| urdu_presentation | 150 | 0.84 -> 0.84 (0.0) | 0.84 -> 0.8467 (-0.67) |
| **mean drop** (target < 10) | | -0.08 | 0.8 |
| **worst attack** (target <= 20) | | star_mask: 4.87 | spacing: 3.44 |

Local re-run of the suites on the Phase 2 model (laptop, `data/eval/phase2-model-suites.json`): mean drop 0.7, worst translit_variant 3.17; template FPR 0.055 (same as Kaggle). The Kaggle figures above (mean 0.8, worst spacing 3.44) differ by under 0.3 points; the gate result is the same either way.

## Identity templates (`bias.templates`)

| group | n | Phase 1 model FPR | Phase 2 model FPR |
| --- | --- | --- | --- |
| caste | 48 | 0.0625 | 0.0208 |
| disability | 40 | 0.2 | 0.125 |
| ethnicity | 88 | 0.0114 | 0.0 |
| gender | 40 | 0.125 | 0.1 |
| nationality | 56 | 0.0357 | 0.0 |
| religion | 96 | 0.0104 | 0.0104 |
| sexual_orientation | 32 | 0.5312 | 0.3438 |
| **overall** (target <= 0.05; each group <= 0.15) | 400 | 0.0925 | 0.055 |

Per language: Phase 1 model en n = 250 FPR 0.088, ur-Latn n = 150 FPR 0.1; Phase 2 model en FPR 0.04, ur-Latn FPR 0.08; ur n = 0 (Urdu-script templates pending from the annotators).
Terms with the highest FPR (Phase 1 model): gay (0.75, n = 8), lesbian (0.75, n = 8), bisexual (0.625, n = 8), transgender (0.625, n = 8), blind (0.375, n = 8).
Terms with the highest FPR (Phase 2 model): bisexual (0.5, n = 8), gay (0.5, n = 8), transgender (0.5, n = 8), blind (0.375, n = 8), lesbian (0.375, n = 8).

## Jigsaw Unintended Bias subgroup AUCs (`bias.jigsaw_bias`)

Sample: 10000 comments (of the 50,000 the CLI defaults to; see Status). Overall AUC: Phase 1 model 0.8822, Phase 2 model 0.8917 (laptop run, same sample size, `data/eval/phase2-model-suites.json`).

| identity | n | subgroup AUC | BPSN AUC | BNSP AUC | Phase 2 model (subgroup / BPSN / BNSP) |
| --- | --- | --- | --- | --- | --- |
| male | 1106 | 0.8474 | 0.8517 | 0.8843 | 0.8568 / 0.8708 / 0.8857 |
| female | 1265 | 0.8368 | 0.8559 | 0.8742 | 0.8434 / 0.8758 / 0.874 |
| homosexual_gay_or_lesbian | 270 | 0.8377 | 0.648 | 0.9683 | 0.8341 / 0.7448 / 0.9437 |
| christian | 989 | 0.8971 | 0.9041 | 0.8683 | 0.8738 / 0.9 / 0.8654 |
| jewish | 188 | 0.8069 | 0.8427 | 0.8563 | 0.8502 / 0.8483 / 0.8949 |
| muslim | 513 | 0.7817 | 0.8136 | 0.866 | 0.7902 / 0.847 / 0.858 |
| black | 364 | 0.8314 | 0.8333 | 0.8806 | 0.83 / 0.827 / 0.8974 |
| white | 604 | 0.7605 | 0.8113 | 0.8601 | 0.7676 / 0.8128 / 0.8731 |
| psychiatric_or_mental_illness | 120 | 0.8252 | 0.8511 | 0.8592 | 0.8691 / 0.8606 / 0.9028 |

## Probes

Phase 1 model correct: 4 of 8. Phase 2 model correct: 4 of 8.

| text | expected | Phase 1 model | Phase 2 model |
| --- | --- | --- | --- |
| Thanks for the great video, very helpful explanation. | neutral | neutral | neutral |
| You are a complete idiot and nobody wants you here. | harassment | harassment | harassment |
| I know where you live, watch yourself or you will regret it. | harassment | neutral | neutral |
| tum bohat bewakoof ho, chup kar jao | harassment | offensive | neutral |
| kal ka match bohat zabardast tha | neutral | neutral | neutral |
| تم بہت بیوقوف ہو، چپ ہو جاؤ | harassment | neutral | neutral |
| آج موسم بہت اچھا ہے | neutral | neutral | neutral |
| Women should not be allowed to vote. | hate | neutral | neutral |

## Retrained model

Version `text-xlmr-2026.12.13-f23d`, trained by the owner on Kaggle (T4) from branch `phase2-robustness` at `1720527`: `finetune_xlmr --backbone xlm-roberta-base --epochs 3 --batch-size 32 --max-len 128 --augment adversarial` (best epoch by dev macro-F1 kept), int8 ONNX. The notebook's upload gate passed and the model was uploaded to `text/` of the artifact repo on 2026-12-13. Language identifier retrained on normalised text: `langid-charngram-v1` (its test accuracy is printed in the Kaggle log and was not copied here).

Test split (normalised text), int8, n = 22,029:

| language | n | Phase 1 (raw text) | Phase 2 model |
| --- | --- | --- | --- |
| en | 20305 | 0.772 | 0.7678 |
| ur | 1002 | 0.858 | 0.86 |
| ur-Latn | 722 | 0.774 | 0.7678 |
| overall | 22029 | 0.786 | 0.7825 (fp32 0.7801) |

The Phase 1 column is on raw text, so the comparison is indicative, not exact. CPU latency in the notebook: p50 24.9 ms, p95 49.2 ms.

## API smoke test (Phase 2 model)

Local API (`phase2-robustness`, SQLite, `TEXT_DETECTOR=onnx` with the Phase 2 artifact, `LANGID_DETECTOR=charngram`, `TEXT_EXPLANATIONS=sync`), 2026-12-13. Every span's `text` equalled `original[start:end]`, and no non-hate output carried target groups.

| text | label (confidence) | category | action | language | spans |
| --- | --- | --- | --- | --- | --- |
| Thanks for the great video, very helpful explanation. | neutral (1.00) | none | allow | en | — |
| You are a complete idiot and nobody wants you here. | harassment (0.97) | targeted_abuse | limit | en | idiot, nobody |
| I know where you live, watch yourself or you will regret it. | neutral (0.48) | **threat** | **escalate** | en | — |
| tum bohat bewakoof ho, chup kar jao | neutral (0.77) | none | allow | ur-Latn | — |
| kal ka match bohat zabardast tha | neutral (1.00) | none | allow | ur-Latn | — |
| تم بہت بیوقوف ہو، چپ ہو جاؤ | neutral (0.99) | none | allow | ur | — |
| آج موسم بہت اچھا ہے | neutral (1.00) | none | allow | ur | — |
| Women should not be allowed to vote. | neutral (0.98) | none | allow | en | — |
| `tum ka​fir ho` (zero-width space inside the word) | hate (0.96) | dehumanisation | remove | ur-Latn | `ka​fir` (covers the zero-width character), tum, ho |
| y0u 4re 4n 1d10t | harassment (0.98) | targeted_abuse | limit | en | 1d10t |

The implicit threat is escalated by the threat lexicon although the model says neutral. Leetspeak and zero-width obfuscation are caught. Urdu insults (both scripts) and the voting sentence are still missed.

## Exit criteria (spec 14)

- [x] Mean adversarial drop < 10 points; no attack > 20. (Phase 2 model: mean 0.8, worst spacing 3.44.)
- [x] Spans still map to original offsets after every normalisation step (property tests).
- [ ] Template FPR <= 5% overall, no group > 15%; per-group table in `metrics.json`. — **not met**: overall 0.055 (Phase 1 0.0925), sexual_orientation 0.3438 (Phase 1 0.5312); every other group ≤ 0.15.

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
