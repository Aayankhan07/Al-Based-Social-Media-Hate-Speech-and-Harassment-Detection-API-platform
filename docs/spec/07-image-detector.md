# 07 — Image / meme detector

Goal: classify images and memes where the hate lives in image + text together, with OCR for English and Urdu script, served on CPU within 15 s (target p95 < 2 s).

## Pipeline

1. **Decode + limits.** PNG/JPEG/WEBP ≤ 5 MB; resize longest side to 1024 for OCR, 224 for CLIP.
2. **OCR.** `easyocr` with languages `["en", "ur"]` (Urdu model available). Output: `ocr_text` and word boxes. Roman Urdu is Latin script, so it comes through the `en` model.
3. **Text branch.** `ocr_text + " " + caption` → text detector (ONNX) → text scores + spans.
4. **Vision branch.** CLIP `openai/clip-vit-base-patch32` image embedding + text embedding of `ocr_text + caption`; a small fusion head (2-layer MLP on `[img_emb, txt_emb, img_emb*txt_emb]`) trained in `ml/train/finetune_meme.py` on Hateful Memes + MultiBully-Ex + our own labelled memes (Phase 5 labelling task, 300–500 memes).
5. **Fusion.** Final scores = `α · text_branch + (1 − α) · vision_head`, α = 0.5 default, tuned on dev. <!-- added during Phase 5 --> α is tuned on a 10 % hold-out of the training split (grid 0.0–1.0, step 0.1, maximising AUROC of harmful-vs-neutral); images with no text and no caption use the vision head alone.
6. **Explanation.** Spans from the text branch over `ocr_text + caption`; `regions` from Grad-CAM over the CLIP vision tower for the predicted class, thresholded to at most 3 boxes, plus OCR word boxes whose words appear in top spans.

<!-- added after Phase 7: image quality -->
**Serving settings in `config.json`.** All are optional; an artifact without them behaves as before.

| key | default | meaning |
| --- | --- | --- |
| `temperature` | 1.0 | divides the fusion head's logits, fitted on the dev split; makes the confidence honest and never changes the head's label |
| `alpha_by_language` | none | α per detected language of the words, e.g. `{"ur": 0.7, "ur-Latn": 0.7}`; other languages use `alpha`. CLIP's text tower is English, so for Urdu and Roman Urdu the text model gets the larger share |
| `ocr_min_side` | 0 | an image whose longest side is smaller is enlarged to this before OCR |
| `ocr_min_conf` | 0.0 | OCR words below this confidence are dropped |

`python -m moderation_ml.image.calibrate --artifact <old> --out <new dir> --memes <jsonl> --settings '<json>'` writes a new artifact with these keys; the weights stay the same. Then run `evaluate_image` on it, which writes the new metrics and version.

## Artifact layout

```
artifacts/image/
  clip/                 HF CLIP weights (or ONNX export)
  fusion_head.pt        or fusion_head.onnx
  version.txt           image-clip-YYYY.MM.DD-xxxx
  metrics.json
```

## Datasets

| id | source | size | labels |
| --- | --- | --- | --- |
| `hateful_memes` | Facebook Hateful Memes (requires accepting licence) | 10,000 | hateful / not |
| `multibully_ex` | MultiBully-Ex (code-mixed Hindi-English) | ~6,000 memes | bullying / not + explanations |
| `own_memes` | collected from public Pakistani meme pages, labelled per the text guideline | 300–500 | four labels + targets |

Mapping: hateful/bullying → `hate` or `harassment` per annotator choice when available, else `hate`; not → `neutral`.

<!-- added during Phase 5 --> `multibully_ex` is deferred: access needs a request to its authors and its file layout is not known yet. Its loader is added to `ml/moderation_ml/image/memes.py` once the data is in hand. Hateful Memes is read from the licensed release laid out as `data/raw/hateful_memes/{img/, train.jsonl, dev_seen.jsonl, test_seen.jsonl}`.

## Evaluation (`ml/eval/evaluate_image.py`)

AUROC and macro-F1 on each dataset; OCR word accuracy on a 100-image hand-checked sample for Urdu script; latency p50/p95 on CPU.

<!-- added during Phase 5 --> Classification metrics use each dataset's provided meme text (Hateful Memes ships it; own memes are transcribed by annotator A), so they measure the model, not OCR. OCR is measured separately as word accuracy on the hand-checked Urdu sample (`--ocr-sample`). Serving latency is measured in the API (Task 11 bench, Task 15).

Phase 5 exit: AUROC ≥ 0.75 on Hateful Memes dev-seen (CLIP baselines report ~0.80–0.87 with larger models; we are CPU-bound), macro-F1 reported on `own_memes`, p95 < 2 s.

## Serving

`apps/api/moderation_api/detectors/image_clip.py` implements `Detector`; heavy imports (`easyocr`, `torch`) happen in `load()` so the API starts without them when `IMAGE_DETECTOR=none`. In Phase 6 this detector moves to its own container (`infra/docker-compose.yml` service `image-detector`) and the API uses `HttpDetector` to call it. <!-- added during Phase 6 --> Done: `apps/api/Dockerfile.image` runs `uvicorn --factory moderation_api.detector_server:create_detector_app` on port 8001; the API sets `IMAGE_DETECTOR_URL` (and `DETECTOR_SHARED_TOKEN` on both sides). The API image then no longer needs torch (`WITH_IMAGE=0`).

<!-- added during Phase 6 --> `IMAGE_DEVICE=cuda` moves CLIP, the fusion head and easyocr to the GPU; build `Dockerfile.image` with `--build-arg TORCH_INDEX=<CUDA wheel index matching the host driver>`.
