# Phase 5 report: images and memes

Working record of Phase 5 results. Every value below is either copied from a produced `metrics.json`, bench output or k6 summary, or marked **pending**. No numbers are estimated. Artifacts (model weights, datasets, raw images) are not committed.

Plan: `docs/superpowers/plans/2026-12-10-phase5-images-memes.md`. Spec: `docs/spec/07-image-detector.md`.

Status: **in progress**. The image endpoint, the fusion model and the console Image tab are live. Open: the latency target (missed on the laptop, not measured with k6 on the Space), `own_memes`, and Urdu-script OCR on real memes.

## Summary

`image-clip-2026.12.12-c300` reaches AUROC 0.7505 on Hateful Memes dev-seen (target ≥ 0.75, met by 0.0005) and 0.783 on test-seen. It was the best of four runs compared on dev-seen, so the dev figure is slightly optimistic. Image requests are slow on CPU: local p95 is 10.1 s against a 2 s target, mostly text detection.

## Data

| dataset | split | records | hateful / not | status |
| --- | --- | --- | --- | --- |
| Hateful Memes | train | 8,500 | 3,019 / 5,481 | used |
| Hateful Memes | dev-seen | 500 | 247 / 253 | used |
| Hateful Memes | test-seen | 1,000 | 490 / 510 | used |
| own_memes | labelled (en / ur / ur-Latn) | 0 | — | pending labelling |

Manifest: `ml/data/manifests/hateful_memes.sha256` (`065d3a2e0784…`, ids, labels and splits of 10,000 records).

Source: two Hugging Face copies, not the official release. Label files and 7,957 of the 10,000 listed images came from `neuralcatcher/hateful_memes`; the 2,043 images it lacks came from `limjiayi/hateful_memes_expanded`, matched by file name. Three of those were spot-checked against their label text. The owner still has to confirm acceptance of the dataset licence.

Inter-annotator agreement (Cohen's κ per label, `own_memes`): pending labelling.

## Model

- Version `image-clip-2026.12.12-c300`: frozen `openai/clip-vit-base-patch32`, fusion head with hidden size 512, 60 epochs, trained on 8,500 memes on the laptop CPU.
- Fusion weight α = 0.0, tuned on a hold-out of train: the text detector's scores do not contribute to the image decision. Meme text still reaches the model through the CLIP text embedding.
- Hateful Memes is labelled hateful / not hateful only, so the head has had no `offensive` or `harassment` examples.
- `config.json`: `dim` 512, `hidden` 512, `alpha` 0.0, `ocr_langs` ["ur", "en"], `ocr_max_side` 1024, `clip_size` 224, `n_train` 8500.

## Metrics

Computed with the meme text the dataset provides, not OCR output (spec 07), so they do not include OCR errors.

| run | train memes | dev-seen n | dev AUROC | dev macro-F1 | dev accuracy | test n | test AUROC | test macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 epochs, hidden 512 | 6,744 | 398 | 0.7158 | 0.6130 | 0.6307 | 815 | 0.7568 | 0.6686 |
| 60 epochs, hidden 512 | 6,744 | 398 | 0.7310 | 0.6133 | 0.6281 | 815 | 0.7620 | 0.6663 |
| 60 epochs, hidden 1024 | 6,744 | 398 | 0.7277 | 0.6040 | 0.6256 | 815 | 0.7725 | 0.6593 |
| **60 epochs, hidden 512, all images (kept)** | 8,500 | 500 | **0.7505** | 0.6493 | 0.6620 | 1,000 | **0.7830** | 0.6845 |

The first three runs used only records whose image was available, so their splits are smaller and not directly comparable with the last row. `own_memes`: pending.

Exit target: AUROC ≥ 0.75 on Hateful Memes dev-seen: **met**.

## OCR

- One easyocr reader for Urdu and English used the Arabic-script recogniser for every line and turned English memes into junk. Fixed in `bef5fde`: English is read by the Latin recogniser, and only lines it reads with confidence < 0.5 are re-read by the Urdu one.
- That fix crashed on tilted text (easyocr returns float corners); the local bench found it. Fixed on branch `phase5-wrapup` with a regression test. **The Space runs the crashing version until this is deployed.**
- Urdu word accuracy: pending (`ocr_sample.csv`, 100 hand-checked images, does not exist). No Urdu-script meme has been tested.

## Latency

Local bench (`scripts/bench_image.py`, laptop i3 CPU, first 50 Hateful Memes images, real artifacts, explanations not included):

| metric | p50 | p95 |
| --- | --- | --- |
| `ImageClipDetector.predict` | 4,686 ms | 10,093 ms |

k6 on the Space (`infra/k6/image.js`): pending (owner, needs an API key). One request seen in the console on 2026-12-12, before the OCR fix, took 7,016 ms.

Exit target: p95 < 2 s on CPU: **not met**. Text detection (CRAFT) takes about 3 s per meme on this laptop even on a 640 px canvas. Remaining options: `ocr_max_side` 768, or a GPU (Phase 6 has the deployment).

## Smoke test

Console Image tab against the Space, 2026-12-12:

| image | label | OCR text quality | regions shown | latency |
| --- | --- | --- | --- | --- |
| neutral photo | pending | n/a | pending | pending |
| English meme | hate (0.84), category slur, targets gender and other | all words read, apostrophe lost | yes, with highlighted words | not recorded |
| Urdu-script meme | pending | pending | pending | pending |

Space health check: `/health` shows `"image": "ok"` (2026-12-12). The Docker image builds on the Space with `WITH_IMAGE=1`.

## Known gaps

- MultiBully-Ex is deferred. A spec note records the decision (spec 07, datasets).
- The head tends to call rude memes `hate`, because its training data has no other harmful label. `own_memes` is the planned remedy.
- End-to-end accuracy with OCR text instead of the dataset's text is not measured.

## Exit checklist

Copied from `docs/spec/14-roadmap-gates.md` (Phase 5):

- [ ] `/v1/moderate/image` live with OCR (en + ur), CLIP fusion, spans + regions. — live; Urdu OCR not yet checked on a real meme.
- [ ] AUROC ≥ 0.75 on Hateful Memes dev; `own_memes` (300–500) labelled and reported; p95 < 2 s. — AUROC 0.7505 met; `own_memes` not labelled; p95 missed.
- [x] Playground image tab with region overlay.
