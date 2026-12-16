# 05 — Text detector

Goal: a multilingual classifier (English, Urdu, Roman Urdu) producing the four labels, target groups and span explanations, served as int8 ONNX on CPU with p95 < 300 ms for texts up to 512 tokens.

## Datasets

| id | source | language | size | labels in source | mapping to ours |
| --- | --- | --- | --- | --- | --- |
| `davidson` | Davidson et al. 2017 (GitHub `t-davidson/hate-speech-and-offensive-language`) | en | ~24,800 tweets | hate / offensive / neither | hate→hate, offensive→offensive, neither→neutral |
| `hatexplain` | HateXplain (HF `hatexplain`) | en | ~20,000 posts | hatespeech / offensive / normal + rationales + targets | hatespeech→hate, offensive→offensive, normal→neutral; rationales→span supervision; targets→target_groups |
| `jigsaw` | Jigsaw Toxic Comment 2018 (Kaggle) | en | ~160,000 | toxic, severe_toxic, obscene, threat, insult, identity_hate | identity_hate→hate; threat or insult (no identity_hate)→harassment; obscene/toxic only→offensive; none→neutral |
| `jigsaw_bias` | Jigsaw Unintended Bias 2019 (Kaggle) | en | sample 50,000 | toxicity + identity annotations | used only for the identity false-positive test set (`08-robustness-bias.md`) |
| `hocurdu` | UEF-HOCUrdu 2025 | ur | 36,000 tweets | hate / offensive / neither | direct |
| `ruold` | RU-OLD (MDPI Algorithms 2025) | ur-Latn | YouTube comments | offensive / not | offensive→offensive; not→neutral (no hate label: excluded from hate-class metrics) |
| `own` | our labelled set (see Labelling) | ur-Latn, ur, en | 1,000–2,000 | all four + targets | direct |

Hateful Memes and MultiBully-Ex are image datasets (`07-image-detector.md`). Instagram sessions are for the thread detector (`06-thread-detector.md`).

Dataset download is scripted (`ml/data/download.py`), never committed. Kaggle datasets need `KAGGLE_USERNAME`/`KAGGLE_KEY`; the script prints manual instructions if missing.

## Unified schema

`ml/data/schema.py` defines one record format written to `data/processed/<dataset>.jsonl`:

```json
{ "id": "davidson:123", "dataset": "davidson", "text": "...", "language": "en",
  "label": "offensive", "target_groups": [], "rationale_spans": [[12, 19]],
  "split": "train", "source_label": "1" }
```

- `language` is the dataset's declared language; for `own`, the annotator's choice.
- `split`: use the source split when it exists; otherwise stratified 80/10/10 by label with a fixed seed (`SEED=20261205`), deduplicated by normalised text across all datasets before splitting (duplicates go to train only).

## Labelling our own data

Guideline: `ml/label/guideline.md` (written in Phase 1, task "Annotation guideline"). Contents: label definitions with 5 examples each in all three languages, the target-group list, edge cases (sarcasm, quoting, reclaimed slurs, religious criticism vs hate), and the rule "when in doubt choose the less severe label and set `uncertain=true`".

Process:

1. Collect 3,000 candidate comments via the YouTube Data API (`ml/data/collect_youtube.py`) from Pakistani/Indian news and entertainment channels; store only comment text, video id, and a salted hash of the author id. Over-sample candidates containing known slur lexicon terms so the labelled set is not 95% neutral.
2. Two annotators per item, in a Google Sheet exported by `ml/label/export_for_labelling.py`; import with `import_labels.py`.
3. Compute Cohen's kappa per label (`ml/label/agreement.py`). Target κ ≥ 0.70. Disagreements resolved by a third annotator.
4. Final set: 1,000–2,000 items, stratified split 70/15/15, stored as `data/processed/own.jsonl` (ignored) with a manifest `ml/data/manifests/own.sha256` committed.

## Normalisation (`apps/api/moderation_api/normalize.py`, shared with `ml/` via copy-free import of the api package)

Applied before language id and inference; original kept for offsets. Steps, in this order: <!-- changed during Phase 2: order and steps adjusted, see note -->

1. Remove zero-width, BOM and control characters (U+200B–U+200F, U+2060, U+FEFF, variation selectors U+FE00–U+FE0F, Cc category except newline; tab and CR become a space).
2. Look-alike letters to Latin: Cyrillic homoglyphs (а е о р с х у і and capitals) and letter emoji (🅰 🅱 🅾 🅿 ⭕ ❌).
3. Unicode NFKC, per base character plus its combining marks.
4. Strip URLs and @mentions at the start of a word (`@user`); keep hashtag words without `#`.
5. Leetspeak map for Latin text: `0→o 1→i 3→e 4→a 5→s 7→t @→a $→s !→i` only inside tokens that contain an ASCII letter; a trailing run of `!` stays punctuation.
6. Urdu script: Arabic letter forms to Urdu (ي/ى→ی, ك→ک, ه→ہ), remove tashkeel and tatweel. Presentation forms were already folded by NFKC (step 3).
7. Join spelled-out words: at least four single Latin letters or three single Urdu letters with one space, `.`, `_`, `*` or `-` between them (`i d i o t` → `idiot`, `ک ت ا` → `کتا`). <!-- added after Phase 7: these got past the word and threat lists -->
8. Collapse runs of the same visible character beyond 3 (`soooooo` → `sooo`); in Urdu script, runs of three or more become one letter; whitespace runs are kept.
9. Roman Urdu spelling folding (Phase 2): map variants to a canonical form (`kafir/kaafir/kafirr`, `chutiya/ch*tiya/chutya`) using `apps/api/moderation_api/lexicons/ur_latn_variants.tsv` (`canonical<TAB>variants<TAB>Urdu form`): exact form first, then with repeated letters squeezed, then `*` as a one-letter wildcard when exactly one entry fits.

`normalize_with_map(text) -> (normalized, OffsetMap)`: `OffsetMap` records, for every normalised character, the original range it came from, so span offsets map back to the original string. Every step except 7 is local to one whitespace-delimited word (step 7 keeps each letter's own range); `apps/api/tests/test_normalize_props.py` checks this after each step alone and after the full pipeline.

<!-- added during Phase 2: invisible characters are removed before NFKC so NFKC sees whole clusters; URLs/mentions are stripped before leetspeak (otherwise `@user` becomes `auser`); repeats collapse after leetspeak and Urdu folding so their output cannot leave a run of four; look-alike folding defends the `homoglyph` and `emoji_sub` attacks of spec 08. The variant lexicon lives in the API package because serving needs it (not in `ml/data/lexicons/`). The ml package imports this module (`pip install --no-deps -e apps/api`), so it stays stdlib-only. Normalisation does not lower-case; only folded Roman Urdu words come out lower case. -->

## Language identification (`langid`)

- Phase 0/1: `heuristic` — if ≥ 30% of letters are in the Arabic Unicode block → `ur`; else if the text matches ≥ 2 words from a Roman Urdu stop-word list (`hai, nahi, kya, mein, tum, yeh, woh, ke, ki, ka, aur, bhi, ho, hain, se, ko, ne`) → `ur-Latn`; else `en`.
- Phase 1 end: `charngram` — a scikit-learn char 1–4-gram TF-IDF + logistic regression trained on `own` + `hocurdu` + `davidson` samples (`ml/train/langid_train.py`), exported with joblib, accuracy target ≥ 97% on the three-way test split.

## Models

### Baseline (`ml/train/baseline_tfidf.py`)

Word 1–2-gram + char 2–5-gram TF-IDF, logistic regression with class weights `balanced`. One model over all languages. Reported in every evaluation as the floor.

### Transformer (`ml/train/finetune_xlmr.py`)

- Backbone: `xlm-roberta-base` (default). Alternatives tried and reported: `google/muril-base-cased`, `bert-base-multilingual-cased`. One config flag `--backbone`.
- Heads: a 4-way softmax (label) and a 9-way sigmoid (target groups, trained only on items with target annotations: `hatexplain`, `own`).
- Loss: cross-entropy with class weights inversely proportional to sqrt of class frequency + BCE for targets (weight 0.5). Rationale supervision (HateXplain spans): auxiliary token-level BCE on the last-layer attention-weighted CLS attribution, weight 0.2 — optional, flag `--rationale-loss`.
- Max length 256 tokens; batch 32; lr 2e-5; 3 epochs; early stop on dev macro-F1; seed 20261205. Runs on Colab/Kaggle T4 in under 2 hours.
- Output: `ml/artifacts/text/<version>/` with HF weights + `metrics.json`.

### Export (`ml/export/to_onnx.py`, `quantize.py`)

- `torch.onnx.export` to ONNX opset 18 with dynamic batch and sequence dimensions; the export is checked on batches of 1, 3 and 64 mixed-length texts and falls back to the TorchScript exporter if the dynamo graph fails that check. <!-- changed during Phase 1: opset 17 forced a lossy down-conversion and a one-sentence sample froze the batch size on Kaggle's PyTorch --> <!-- added during Phase 1: optimum dropped; it was unused by the export code and its transformers pin broke dependency resolution -->
- Dynamic int8 quantisation with `onnxruntime.quantization.quantize_dynamic`.
- Accuracy check: quantised vs fp32 macro-F1 drop must be < 1 point; otherwise keep fp32 and note it in `metrics.json`.
- Layout per `04-detector-interface.md`.

### Serving (`apps/api/moderation_api/detectors/text_onnx.py`)

- Loads tokenizer + ONNX session (`onnxruntime` CPU, intra-op threads = `ONNX_THREADS`, default 2).
- `predict`: normalise → tokenise (truncate 256) → run → softmax → label, scores, targets (sigmoid > 0.5, reported only when the label is `hate`) <!-- changed during Phase 2 -->.
- Explanation: occlusion (`explain.py`): split the normalised text into word tokens; build up to 32 variants each with one word replaced by the mask token; batch-run; weight = max(0, p_label(original) − p_label(masked)); normalise to [0,1]; keep top 10; map back via `OffsetMap`. Skip occlusion when `label == neutral` (spans empty, method `"none"`) to save latency. With `TEXT_EXPLANATIONS=deferred` (default) `predict()` returns method `"pending"` for flagged texts and occlusion runs in `explain()` after the response; `sync` computes it inside the request. <!-- added during Phase 1 -->

## Evaluation (`ml/eval/evaluate.py`)

Writes `metrics.json`:

```json
{
  "version": "text-xlmr-2026.12.05-a3f1",
  "overall": { "macro_f1": 0.0, "accuracy": 0.0 },
  "per_language": { "en": { "macro_f1": 0.0, "per_class": { "hate": { "p": 0, "r": 0, "f1": 0 } } }, "ur": {}, "ur-Latn": {} },
  "per_dataset": { "davidson": {}, "own": {} },
  "confusion": [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]],
  "targets": { "micro_f1": 0.0 },
  "latency_cpu_ms": { "p50": 0, "p95": 0, "batch1_seq128": 0 },
  "quantized": true
}
```

Phase 1 exit targets: macro-F1 ≥ 0.75 (en), ≥ 0.70 (ur), ≥ 0.65 (ur-Latn) on the held-out splits; `own` reported separately with no target (it is the honest number).

## Versioning

`version = f"text-{backbone_short}-{YYYY.MM.DD}-{sha[:4]}"` where `sha` is the SHA-256 of `metrics.json` + dataset manifest hashes. Registered in `model_versions` by `ml/export/register.py` with status `candidate`.
