# Multilingual content-moderation API: final report

Status: skeleton. A number appears here only if it is already recorded in a phase report (the source is named next to it). Everything else is **pending** until copied from the named source file; nothing is estimated.

## Abstract
Pending (written last).

## 1. Problem and goals
Source: `Project-Proposal.pdf`, `docs/spec/00-overview.md`.

## 2. Architecture
Source: `docs/spec/01-architecture.md`. Figure: component diagram (request path, detectors, console, extension).

## 3. Data
Dataset manifests (hashes): `ml/data/manifests/*.sha256`. Record counts after de-duplication, from `docs/phase-reports/phase1.md`:

| dataset | language | records |
| --- | --- | --- |
| davidson | en | 24,511 |
| hatexplain | en | 19,192 |
| jigsaw | en | 159,290 |
| ruhsold | ur-Latn | 7,200 |
| urdu_abusive | ur | 2,168 |
| hs_urdu | ur | 7,815 |

Not available (`docs/phase-reports/phase1.md`): `hocurdu` (not public), `ruold` (public release not confirmed). **Our own dataset (`own`) was not collected** (it needs ethics approval, a YouTube API key and annotators), so no number in this report comes from our own data. `harassment` examples exist only in Jigsaw (English); Urdu and Roman Urdu have no `harassment` class in any source. Hateful Memes (images) and synthetic threads are described in `docs/phase-reports/phase5.md` and `phase4.md`; `own_memes` has 0 labelled items (`phase5.md`). Ethics and privacy policy: `docs/spec/13-privacy-security.md`; labelling guideline: `ml/moderation_ml/label/guideline.md` (written, not yet applied to collected data). Inter-annotator κ: **pending** (no labelling has happened; source would be `label/agreement.py` output).

## 4. Models
Text (XLM-R, ONNX int8), baseline (TF-IDF + logistic regression), images (OCR + CLIP fusion), threads (rules over text-detector scores). Sources: `docs/spec/05-text-detector.md`, `06`, `07`, phase reports 1, 4, 5.

Recorded in the phase reports:

- Phase 1 text model `text-xlmr-2026.12.09-09a2`: `xlm-roberta-base`, trained on the `train` split of the six datasets above (n = 176,135), 2 epochs (`phase1.md`).
- Phase 2 text model `text-xlmr-2026.12.13-f23d`: 3 epochs with adversarial augmentation (`phase2.md`).
- Image model `image-clip-2026.12.12-c300`: frozen `openai/clip-vit-base-patch32` plus a fusion head, trained on 8,500 memes; fusion weight 0.0 (`phase5.md`).
- Thread detector `thread-v1`: rule-based; evaluated on **synthetic sessions only** because the real session dataset was not obtained (`phase4.md`).

## 5. Evaluation
Held-out `test` split, n = 22,029, macro-F1 (source: `docs/phase-reports/phase1.md` for the baseline and Phase 1 model, `docs/phase-reports/phase2.md` for the Phase 2 model; Phase 2 numbers are on normalised text, Phase 1 on raw text, so the comparison is indicative):

| language | n | baseline (`phase1.md`) | Phase 1 XLM-R (`phase1.md`) | Phase 2 XLM-R (`phase2.md`) |
| --- | --- | --- | --- | --- |
| en | 20,305 | 0.725 | 0.772 | 0.7678 |
| ur | 1,002 | 0.857 | 0.858 | 0.86 |
| ur-Latn | 722 | 0.757 | 0.774 | 0.7678 |
| overall | 22,029 | 0.746 | 0.786 | 0.7825 |

Image model: test AUROC 0.7830 and dev-seen AUROC 0.7505 on Hateful Memes, computed with the dataset's own meme text, not OCR output (`phase5.md`). Confusion matrix, per-dataset results of the model in production, latency and the model card: **pending** (source: active version `metrics.json`, `docs/model-card.md` once generated). Own-data results: none exist.

## 6. Robustness and bias
Recorded (`docs/phase-reports/phase2.md`): for the Phase 2 model the mean adversarial drop is 0.8 points and the worst attack (spacing) 3.44 points; the identity-template false-positive-rate gate is **not met** (overall 0.055 against a target of at most 0.05; sexual_orientation 0.3438 against at most 0.15). The per-attack and per-group tables are **pending** here (source: `metrics.json` `robustness`, `bias`; `phase2.md`).

## 7. External benchmark
Ours, baseline and Detoxify were measured on the same 22,029 test items on a laptop CPU: overall macro-F1 0.781, 0.745 and 0.489. The baseline matches ours on Urdu and Roman Urdu and has a lower identity false-positive rate (0.013 against 0.050). Llama Guard 3 and ShieldGemma: **pending** (owner GPU runs). Full table: `docs/benchmark/2026-12-16.md`; reading notes: `docs/phase-reports/phase7.md`. Label mapping and caveats (including that Detoxify is an English model, so `ur` and `ur-Latn` are outside its scope) are copied from the same file. Price sources for cost: **pending** (owner).

Detoxify's training data: according to the `detoxify` package README, its `unbiased` model is trained on Jigsaw's "Unintended Bias in Toxicity Classification" challenge (Civil Comments). Our `jigsaw` dataset is the 2018 "Toxic Comment Classification Challenge" (`ml/moderation_ml/data/download.py` fetches `jigsaw-toxic-comment-classification-challenge`; `docs/phase-reports/phase1.md` lists it only as `jigsaw`), and our bias evaluation also uses the Unintended Bias data (`jigsaw_bias`). These are different Jigsaw releases, but overlap between Detoxify's training data and our Jigsaw test split, or the `jigsaw_bias` data, is possible and was **not verified**. The README statement itself was not re-read while writing this report.

## 8. Human review and governance
Review cycle, κ between reviewers, shadow report, promotion and rollback: **pending** (source: `docs/phase-reports/phase3.md`; its exit table lists these as pending).

## 9. Platform and operations
Latency (k6), deployment, observability, cost: **pending** (sources: `infra/k6/results/`, `docs/phase-reports/phase1.md`, `phase6.md`; the Phase 6 report states nothing has been measured on the hosted services yet).

## 10. Security and privacy
Source: `docs/security-review.md` (an agent-written review against the OWASP API Top 10, not an independent audit; it lists open findings), `docs/security/dependency-audit.md`.

## 11. Developer experience
Outside-developer test: **pending** (source: `docs/release/outside-developer-test.md`). Chrome extension demo: **pending** (source: `docs/phase-reports/phase7.md`). Documentation: `docs/quickstart.md`.

## 12. Limitations and future work
Source: `docs/model-card.md` (Limitations, once generated), spec 14 "Optional extensions", and the known-gaps sections of the phase reports.

## References
Pending: cite each dataset and external model from its own page or paper.
