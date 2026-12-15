# External benchmark runbook (spec 12)

Every system is scored on the identical test split (`data/processed/*.jsonl`, `split == "test"`),
the 500-item adversarial suite and the identity templates. Each system runs where it can (laptop
CPU or a GPU host) and writes one run file; `combine` checks that all runs used the same items
(`items_sha256`, `suite_sha256`) and adds cost. Numbers are never typed by hand.

All commands run from the repository root with the ml virtualenv.

## Resumable cache and subsets

- Every `run` writes a prediction cache `ml/artifacts/benchmark/cache/<system>.jsonl` (text hashes,
  labels, adapter version and a parse-error flag; never text). Rerun the same command after an
  interruption and finished items are not scored again. Lines written under another adapter
  version (a new artifact or package) are ignored, so a changed model is never served stale
  labels. A truncated last line from a killed run is skipped. Use `--cache-dir` to relocate it;
  delete the file to force a fresh run.
- `--max-items N` scores a deterministic sample of N test items, stratified by dataset (seed 42),
  when the full split is too slow for a system. The run JSON records `n_items`, `n_items_total`
  and `subset`. The sample changes `items_sha256`, so `combine` refuses to mix subset and
  full-split runs: use the same `--max-items` for every system (or none for all).
- Macro-F1 in the benchmark averages over the labels that occur in the **gold** labels of each
  slice (overall, per language, per dataset), the same for every system, and the run JSON records
  it as `macro_f1_labels: "gold labels of the slice"`. `evaluate.py` (and so a model's
  `metrics.json`) averages over labels in gold or predictions, so the numbers can differ slightly
  for the same model; `ur` and `ur-Latn` have no `harassment` gold examples, so a system that
  predicts that class there is no longer scored against a third term. `combine` refuses runs that
  do not record the same definition.
- Latency is the median single-text call over a fixed sample of `--latency-n` items (stratified
  by dataset, seed 42, the same for every system) after one discarded warm-up call, so loading
  the model is not in the sample; the run JSON records the sample in `latency_sample`.
- `--cost` with a system name that is not one of the five systems is an error.
- `parse_errors` counts unparseable model outputs met while scoring the test items, once each.
- `command` and `hardware` are stored in the run file and end up in public JSON: paths under the
  repository are written relative; do not put personal paths or hostnames in `--hardware`.

## 1. CPU systems (laptop; agents can run these)

```bash
ml/.venv/Scripts/python -m moderation_ml.eval.benchmark_external run --system baseline \
  --artifact data/artifacts-baseline --hardware "<CPU model>" --out ml/artifacts/benchmark/runs/baseline.json
ml/.venv/Scripts/python -m moderation_ml.eval.benchmark_external run --system ours \
  --artifact <active artifact> --hardware "<CPU model>" --out ml/artifacts/benchmark/runs/ours.json
ml/.venv/Scripts/pip install -e "ml[bench]"   # downloads the detoxify package and, on first use, its checkpoint
ml/.venv/Scripts/python -m moderation_ml.eval.benchmark_external run --system detoxify \
  --hardware "<CPU model>" --out ml/artifacts/benchmark/runs/detoxify.json
```

`--artifact` for `ours` (`<active artifact>`) is the folder of the **active** text version (its
`version.txt` must equal the active version). Warning: `data/artifacts/text` is the Phase 1 model;
`data/artifacts-phase2/text` is `text-xlmr-2026.12.13-f23d` (with robustness and bias blocks).
Check `version.txt` before running.

The six-dataset baseline is `data/artifacts-baseline` (see `docs/phase-reports/phase1.md`), not
`ml/artifacts/baseline`, which is an early two-dataset model. Its `metrics.json` must cover all
datasets of the test split. The baseline's cache version carries a short hash of `model.joblib`, so
a different artifact never reuses cached labels. Get the CPU model with `python -c "import platform; print(platform.processor())"`.

## 2. GPU systems (owner)

Both models are gated: accept each licence on its Hugging Face page while signed in, and confirm the
ids `meta-llama/Llama-Guard-3-8B` and `google/shieldgemma-2b` are the ones on the Hub (pass
`--hub-id` if they differ). On the GPU host (Colab or Kaggle):

1. Clone the repository and `pip install -e ml -e apps/api --no-deps` (plus `pip install bitsandbytes`
   for 8-bit loading), then `huggingface-cli login` with a read token.
2. Upload `data/processed/*.jsonl` (needed for the identical test items). This includes the `own`
   YouTube comments; decide first whether uploading them to the GPU host is acceptable under
   `docs/spec/13-privacy-security.md`. Excluding any file changes `items_sha256`, and `combine` will
   then refuse to mix the run with the CPU runs, so all five systems must use the same files.
3. ShieldGemma only: create `data/benchmark/shieldgemma_prompt.json` (never committed) with the
   prompt template and the four policy texts copied from the model card:
   `{"template": "...{user_content}...{policy}...", "policies": {"hate": "...", "harassment": "...", "dangerous": "...", "sexual": "..."}}`.
4. Run (the cache in `ml/artifacts/benchmark/cache/` lets an interrupted run resume):

```bash
python -m moderation_ml.eval.benchmark_external run --system llama_guard_3 --device cuda \
  --load-in-8bit --hardware "<GPU name>" --out ml/artifacts/benchmark/runs/llama_guard_3.json
python -m moderation_ml.eval.benchmark_external run --system shieldgemma --device cuda \
  --shieldgemma-prompt data/benchmark/shieldgemma_prompt.json --hardware "<GPU name>" \
  --out ml/artifacts/benchmark/runs/shieldgemma.json
```

Whether the 8B model fits a 16 GB GPU without `--load-in-8bit` is unknown; try 8-bit first.
Download the two run files back to `ml/artifacts/benchmark/runs/` on the laptop. They contain
numbers and hashes only.

## 3. Combine with cost

Cost per 1,000 requests = published hourly price × median single-request latency (or an API price
per 1,000). Take each price from the provider's published price page on the day of the run and
write the source next to the table in the report.

```bash
ml/.venv/Scripts/python -m moderation_ml.eval.benchmark_external combine ml/artifacts/benchmark/runs/*.json \
  --cost llama_guard_3=hourly:<usd> --cost shieldgemma=hourly:<usd> \
  --cost ours=hourly:<usd> --cost baseline=hourly:<usd> --cost detoxify=hourly:<usd>
mkdir -p docs/benchmark && cp ml/artifacts/benchmark/<date>.json ml/artifacts/benchmark/<date>.md docs/benchmark/
```

A system without `--cost` shows cost **pending**.

## 4. Model card and console

```bash
ml/.venv/Scripts/python -m moderation_ml.eval.model_card --metrics <active artifact>/metrics.json \
  --benchmark docs/benchmark/<date>.json --out docs/model-card.md
DATABASE_URL=<production> apps/api/.venv/Scripts/python -m moderation_api.cli attach-metrics \
  <active text version> docs/benchmark/<date>.json --key benchmark --actor <your user id>
```

`attach-metrics` refuses a benchmark whose `systems.ours.version` is missing or differs from `<active text version>`: the run must be measured on that exact artifact (rerun `ours` with the right `--artifact` if it says so).

Then open the console `/evaluation` page and check the benchmark table.
