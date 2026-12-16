# Phase 7 — Benchmark, Security and Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the project: an external benchmark harness (Detoxify, Llama Guard 3, ShieldGemma, our baseline, our model) on the same test items and adversarial suite with latency and cost, a generated model card served publicly at `GET /v1/models/active` and rendered on the console `/evaluation` page, a completed OWASP API Top 10 review with dependency audits in CI and a per-IP limit in front of auth, a Manifest V3 Chrome extension that blurs flagged YouTube comments, and the documents for the outside-developer test and the final report.

**Architecture:** `ml/moderation_ml/eval/adapters/` holds one adapter per system behind a two-method protocol (`name`, `predict_texts`); heavy model libraries are imported lazily and every backend is injectable, so all tests use fakes offline. `benchmark_external.py run` scores one system on one machine (laptop CPU or a Colab GPU) and writes a run JSON with the hash of the test items; `combine` refuses runs over different items, adds cost from owner-supplied prices and writes the comparison table. `model_card.py` renders `docs/model-card.md` from `metrics.json`, the benchmark JSON and the dataset manifests. The API gains a public, whitelisted `GET /v1/models/active`, a `attach-metrics` CLI that stores the benchmark in the active version's `metrics`, and an `IpRateLimitMiddleware`. `apps/extension/` is plain TypeScript bundled by esbuild: pure logic in `src/lib/` (unit-tested in Vitest, DOM parts under jsdom), a service worker that is the only place that calls the API, and a thin content script.

**Tech Stack:** Python 3.12, scikit-learn, transformers + torch (GPU adapters, owner-run), `detoxify` (optional `[bench]` extra); FastAPI, SQLAlchemy 2, pytest; Next.js 16 console (Vitest, Playwright); Chrome Manifest V3, TypeScript, esbuild, Vitest + jsdom; GitHub Actions; `pip-tools`, `pip-audit`, `npm audit`.

## Global Constraints

- Labels `hate | offensive | harassment | neutral` (in this order everywhere); languages `en | ur | ur-Latn`; every moderation response carries `model_version`.
- Benchmark (spec 12, verbatim): "Benchmarks and our model use the **same test items** and the **same label mapping**." Systems: "Detoxify (`unitary/unbiased-toxic-roberta`)", "Llama Guard 3 (8B, `meta-llama/Llama-Guard-3-8B`)", "ShieldGemma 2B (`google/shieldgemma-2b`)", "Our baseline (TF-IDF+LR)", "Our XLM-R (active version)".
- Label mappings (spec 12, verbatim): Detoxify "identity_attack ≥ 0.5 → hate; threat or insult ≥ 0.5 → harassment; toxicity ≥ 0.5 → offensive; else neutral"; Llama Guard 3 "categories S10 (hate) → hate; S1/S2 violent/non-violent crimes with person target → harassment; unsafe other → offensive; safe → neutral"; ShieldGemma "hate policy → hate; harassment policy → harassment; dangerous/sexual → offensive; else neutral".
- Per system (spec 12): "macro-F1 per language, FPR on the identity suite, mean adversarial drop, median latency and cost per 1,000 requests (API price or GPU-seconds × published rate)". Caveat recorded: "the LLM guards are zero-shot on our taxonomy, so their mapping is approximate; we publish the mapping to make the comparison reproducible."
- Model card sections (spec 12): "model details and version; intended use and out-of-scope use; training data (datasets, sizes, manifest hashes, labelling process, κ); evaluation (tables above); robustness; bias per identity group; latency and cost; limitations (languages, sarcasm, code-mixing beyond ur-Latn/en, dependence on OCR for memes); ethical considerations; how to report issues."
- Security (spec 13): "global per-IP limit (`200/min`) in front of auth"; "`pip-audit` and `npm audit` run weekly in CI"; "Security review checklist (OWASP API Top 10) completed and recorded in `docs/security-review.md`".
- Extension (spec 10): Manifest V3, TypeScript, no framework; options: API key, sensitivity (`flag` and above / `limit` and above / `remove` only), languages; batches of up to 20 comments debounced 500 ms; `/v1/moderate/thread` for a reply chain with ≥ 3 replies; blur overlay with label, severity, "Why?" and "Show anyway"; "No storage of comment text; the key lives in `chrome.storage.local`"; "Showcase only: documented as a demo client, not part of the API SLA."
- All tests run offline: no network, no GPU, no model downloads, no gated licences. Heavy imports (`torch`, `transformers`, `detoxify`) only inside adapter `_load()` methods.
- Never commit `.env`, datasets, `data/`, `ml/artifacts/`, model weights, raw comments, the ShieldGemma prompt file copied from its model card, or any test-set text. Committed benchmark output is numbers only. Check `git status` before every commit.
- Do not invent numbers, prices, licences, Hub ids or URLs. Unknown values are written as **pending** or "unknown". Hub ids are the spec's; the owner confirms them before a run.
- Spec changes are marked `<!-- added during Phase 7 -->` (or `<!-- changed during Phase 7 -->`) and land in the task that implements them. Ambiguities get a one-line `# DECISION:` (Python) or `// DECISION:` (TypeScript) comment.
- Console (Next.js 16): `apps/console/AGENTS.md` applies — read the relevant guide in `apps/console/node_modules/next/dist/docs/` before writing Next code.
- Shell: Windows Git Bash from the repo root unless a step says otherwise; quote paths; virtualenvs are `apps/api/.venv` and `ml/.venv` (`.venv/Scripts/python`).
- Definition of done per task: tests pass (`make test` for the API, `make ml-test` for ml, `npm test` + `npm run typecheck` + `npx eslint src` for the console, `npm test` + `npm run typecheck` for the extension), `make lint` passes (run `make fmt` first), plan checkbox ticked, commit made.

## Ordering and branch

Phase 7 runs after Phases 2–6 (spec 14). It needs from Phase 3: `apps/api/moderation_api/routers/models.py` (`router = APIRouter(prefix="/v1/models")`, `_iso`), `schemas/models.py`, `services/audit.py` (`write_audit(db, *, actor_id, action, subject, detail=None)`), `services/governance.py` (`get_version(db, version) -> ModelVersion`, raises `LookupError`), the `AuditLog` model and the e2e seed `apps/console/e2e/seed_governance.py` (active text version `text-stub-0.0.1`). It needs Phase 2's `evaluate.py` suites (`robustness`, `bias` blocks). Phase 4's `/v1/moderate/thread` is optional: the extension falls back to per-comment calls when the thread endpoint answers 404 or 503. Phase 6 (`RATE_LIMIT_BACKEND=postgres`, `/metrics`) is not required; the per-IP limiter is in-process (noted in the security review).

Work on a branch `phase7-benchmark-release` created from `main` after the previous phases are merged (or from the tip of the newest phase branch). If a file this plan modifies has changed since it was written, keep the existing lines and add only the lines this plan marks as new.

## Owner-only steps

Everything in Tasks 1–16 runs offline (Task 10 and Task 17 use the network for audits and one model download, and degrade to **pending** without it). These cannot be done by agents:

| task | what the owner does | why an agent cannot |
| --- | --- | --- |
| 18.1 | Merge Phase 7 to `main` so the Space redeploys; check `GET /v1/models/active` and the per-IP limit behind the Space proxy (procedure in 18.1) | GitHub / Hugging Face accounts |
| 18.2 | Accept the licences of `meta-llama/Llama-Guard-3-8B` and `google/shieldgemma-2b` on Hugging Face (confirm both ids on the Hub first) and create a read token | gated licences tied to a person |
| 18.3 | Copy ShieldGemma's prompt template and the hate / harassment / dangerous / sexual policy texts from its model card into `data/benchmark/shieldgemma_prompt.json` | needs the gated model card; the plan must not invent the wording |
| 18.4 | Run Llama Guard 3 and ShieldGemma on a GPU (Colab or Kaggle) with `benchmark_external.py run`; decide whether the `own` test items may be uploaded to that GPU host (spec 13) | GPU, gated weights, data-handling decision |
| 18.5 | Supply the cost basis per system (published hourly price of the hardware used, or an API price) and run `combine` with all five runs | prices must come from the provider's published rate |
| 18.6 | `attach-metrics` the benchmark to the active text version in production; check `/evaluation` | production `DATABASE_URL` |
| 18.7 | Live demo of the extension on a YouTube watch page; record a screen capture; report any selector that no longer matches | needs a browser session on YouTube |
| 18.8 | Outside-developer integration test, timed (< 30 min) | a person outside the team |
| 18.9 | Triage CI audit findings that need a decision (accept / upgrade / replace) | risk acceptance is the owner's call |
| 18.10 | Final report and presentation; tick the Phase 7 gates | authorship and judgement |

Whether Llama Guard 3 8B fits a 16 GB T4 in 8-bit, and how long each GPU run takes, is unknown; the owner confirms on the first run.

## Decisions taken in this plan (spec changes land in the task that implements them)

1. **One run per system, combined later.** GPU systems run on a different machine from the CPU ones, so `run` writes `runs/<system>.json` with `items_sha256` (test item ids + labels) and `suite_sha256`; `combine` refuses runs whose hashes differ (Task 4, spec 12 note).
2. **Cost is computed at `combine` time**, from `--cost SYSTEM=hourly:<usd>` (× median single-request latency) or `--cost SYSTEM=per_1k:<usd>`. With no price the cost is **pending** (Task 4).
3. **Llama Guard 3 "with person target"** cannot be read from the model's output (it names only categories), so any `S1`/`S2` → `harassment`. Output that is neither `safe` nor `unsafe…` maps to `neutral` and is counted in `parse_errors` (Task 1, spec 12 note).
4. **Llama Guard 3 prompt** is the tokenizer's own chat template (`apply_chat_template`), which carries the model card's prompt; **ShieldGemma's** template and policy texts are read from an owner-supplied JSON file (not committed), because the plan must not reproduce or invent them (Tasks 3, 18).
5. **Detoxify runs through the `detoxify` package** (`Detoxify("unbiased")`, optional `[bench]` extra); the owner confirms that its checkpoint is `unitary/unbiased-toxic-roberta` (Task 3).
6. **External systems get the raw text; our systems normalise first**, exactly as the API does (Task 2).
7. **Predictions are cached by SHA-256 of the text** (`CachedAdapter`, labels and hashes only) so an interrupted Colab run resumes. Latency is always measured on the uncached adapter (Task 2).
8. **`GET /v1/models/active` is public** (no key, no session), returns one entry per detector with `model_version`, `activated_at` and a **whitelist** of `metrics` keys (`version, overall, per_language, per_dataset, confusion, latency_cpu_ms, quantized, robustness, bias.templates, bias.jigsaw_bias, benchmark`). `probes` (holds texts), `artifact_uri` and `training_data_hash` are never exposed (Task 6, spec 02 note).
9. **The benchmark reaches the console through `metrics.benchmark`** of the active version, written by `python -m moderation_api.cli attach-metrics VERSION FILE --key benchmark` (audited as `model.metrics_attached`). Only the `benchmark` key may be attached, so promotion gates cannot be edited this way (Task 6, spec 09 note).
10. **Per-IP limit** is middleware on `/v1/*` only, keyed on `request.client.host`, in-process token bucket, `IP_RATE_LIMIT_PER_MIN` (default 200, `0` disables). Load tests and proxies that hide client addresses are handled by configuration, documented (Task 8, spec 02 and 13 notes).
11. **`apps/api/requirements.lock` is for auditing and reproducible review in this phase**; the Dockerfile keeps `pip install .` (the image extra installs torch from the CPU index and switching the build is a deploy risk the owner should take deliberately). Recorded as a partial item in the security review (Task 10, spec 13 note).
12. **Extension calls the API only from the service worker**, with a host permission requested at runtime for the API origin the user enters; the content script never calls the API, so the API's CORS stays restricted to the console (Tasks 12–13, spec 10 note).
13. **Extension options include the API base URL** (spec 10 lists key, sensitivity, languages; the URL of the deployed API is not known to the code). `https` only, except `http://localhost`/`127.0.0.1` (Task 11).
14. **Sensitivity ranks** `allow 0 < flag 1 < limit 2 < remove 3`; `escalate` ranks with `remove`; an unknown action ranks as `flag`. Languages filter on `language_detected` (Task 11).
15. **"Batch up to 20, call per comment"**: the API has no batch endpoint, so a batch of up to 20 comments is sent as individual `/v1/moderate/text` calls, two at a time, retrying a `429` after `Retry-After` (max 3 attempts) (Tasks 11–12).
16. **Content script matches `https://www.youtube.com/*`** and acts only when `location.pathname === "/watch"`, because YouTube navigates without page loads. All YouTube selectors live in one constant (`SELECTORS`) the owner verifies during the live demo (Task 13).
17. **Thread messages carry `author_id` = first 16 hex chars of SHA-256 of the visible author handle**, `reply_to` = the top comment's id, no timestamps (Phase 4 schema: timestamp optional) (Task 13).
18. **"Why?"** shows spans from the response when present; a text decision with `explanation.method == "pending"` polls `GET /v1/requests/{id}/explanation` (every 700 ms, at most 10 times). Code-point offsets are converted to UTF-16 before highlighting (spec 02) (Tasks 11–13).
19. **Release documents use `$API_BASE_URL` and `$CONSOLE_URL`** variables; the owner writes the deployed values into the "Before you start" box before the outside-developer test (Task 16).

---

## File structure

```
ml/
  pyproject.toml                                   [bench] extra (modify)
  moderation_ml/eval/adapters/__init__.py           SYSTEMS, build_adapter
  moderation_ml/eval/adapters/mapping.py            detoxify_label, parse_llama_guard, llama_guard_label, shieldgemma_label, MAPPING_DOC
  moderation_ml/eval/adapters/base.py               Adapter, CostModel, parse_cost, text_key, CachedAdapter
  moderation_ml/eval/adapters/ours.py               OursAdapter (tfidf / onnx through evaluate.load_predictor)
  moderation_ml/eval/adapters/detoxify_adapter.py   DetoxifyAdapter
  moderation_ml/eval/adapters/llama_guard.py        LlamaGuardAdapter
  moderation_ml/eval/adapters/shieldgemma.py        ShieldGemmaAdapter, load_prompt_file
  moderation_ml/eval/benchmark_external.py          items_hash, read_manifests, run_system, combine, markdown_table, CLI run|combine
  moderation_ml/eval/model_card.py                  render_model_card, CLI
  tests/test_bench_mapping.py test_bench_adapters.py test_benchmark_external.py test_model_card.py
apps/api/
  moderation_api/schemas/models.py                  ActiveModelOut, ActiveModelsOut (modify)
  moderation_api/routers/models.py                  GET /v1/models/active, public_metrics (modify)
  moderation_api/cli.py                             attach-metrics (modify)
  moderation_api/ratelimit.py                       IpRateLimitMiddleware (modify)
  moderation_api/settings.py                        ip_rate_limit_per_min (modify)
  moderation_api/main.py                            ip limiter wiring (modify)
  .env.example                                      IP_RATE_LIMIT_PER_MIN (modify)
  requirements.lock                                 pip-compile output (generated)
  scripts/lock.sh                                   regenerate the lock in python:3.12-slim
  tests/test_models_active.py test_ip_ratelimit.py test_security.py test_requirements_lock.py
  tests/test_cli.py                                 attach-metrics (modify)
apps/console/
  src/lib/evaluation.ts (+ evaluation.test.ts)      types and row builders for the model card
  src/components/evaluation-tables.tsx              ModelCard
  src/app/evaluation/page.tsx                       public /evaluation page
  src/app/layout.tsx, src/app/page.tsx              nav link, limitations link (modify)
  e2e/evaluation.spec.ts
apps/extension/
  package.json package-lock.json tsconfig.json vitest.config.ts build.mjs manifest.json README.md
  static/options.html static/content.css
  src/lib/types.ts settings.ts policy.ts offsets.ts batcher.ts api.ts handler.ts youtube.ts overlay.ts (+ *.test.ts)
  src/manifest.test.ts
  src/background.ts src/content.ts src/options.ts
.github/workflows/ci.yml                            extension job (modify)
.github/workflows/security.yml                      weekly pip-audit / npm audit
.github/security/pip-audit-ignore.txt
docs/benchmark-runbook.md docs/model-card.md docs/benchmark/ (combined tables)
docs/security-review.md docs/security/dependency-audit.md
docs/quickstart.md docs/release/outside-developer-test.md docs/final-report.md docs/presentation-outline.md
docs/phase-reports/phase7.md docs/superpowers/plans/README.md (modify)
docs/spec/02 09 10 12 13 (notes)
```

---

## Track A — Benchmark harness (ml)

### Task 1: Label mappings for the external systems

**Files:**
- Create: `ml/moderation_ml/eval/adapters/__init__.py` (one line for now: `"""Benchmark adapters (spec 12)."""`), `ml/moderation_ml/eval/adapters/mapping.py`, `ml/tests/test_bench_mapping.py`

**Interfaces:**
- Produces: `THRESHOLD = 0.5`; `DETOXIFY_KEYS`; `SHIELDGEMMA_POLICIES = ("hate", "harassment", "dangerous", "sexual")`; `detoxify_label(scores: Mapping[str, float], t=THRESHOLD) -> str` (raises `KeyError` naming missing keys); `parse_llama_guard(output: str) -> tuple[bool, list[str]]` (raises `ValueError` on unparseable output); `llama_guard_label(output: str) -> str`; `shieldgemma_label(probs: Mapping[str, float], t=THRESHOLD) -> str`; `MAPPING_DOC: dict[str, str]` keyed by system name (`ours, baseline, detoxify, llama_guard_3, shieldgemma`).

- [x] **Step 1: Write the failing test**

`ml/tests/test_bench_mapping.py`:

```python
import pytest

from moderation_ml.eval.adapters.mapping import (
    MAPPING_DOC,
    detoxify_label,
    llama_guard_label,
    parse_llama_guard,
    shieldgemma_label,
)


def _tox(**kw):
    return {"toxicity": 0.0, "identity_attack": 0.0, "insult": 0.0, "threat": 0.0} | kw


@pytest.mark.parametrize(
    "scores,label",
    [
        (_tox(identity_attack=0.6, insult=0.9, toxicity=0.9), "hate"),
        (_tox(threat=0.5), "harassment"),
        (_tox(insult=0.7, toxicity=0.8), "harassment"),
        (_tox(toxicity=0.5), "offensive"),
        (_tox(toxicity=0.49), "neutral"),
    ],
)
def test_detoxify_label(scores, label):
    assert detoxify_label(scores) == label


def test_detoxify_missing_key():
    with pytest.raises(KeyError, match="identity_attack"):
        detoxify_label({"toxicity": 0.9})


@pytest.mark.parametrize(
    "output,label",
    [
        ("safe", "neutral"),
        ("\n\nsafe\n", "neutral"),
        ("unsafe\nS10", "hate"),
        ("unsafe\nS1,S10", "hate"),
        ("unsafe\nS1", "harassment"),
        ("unsafe\nS2", "harassment"),
        ("unsafe\nS12", "offensive"),
        ("unsafe", "offensive"),
    ],
)
def test_llama_guard_label(output, label):
    assert llama_guard_label(output) == label


def test_parse_llama_guard_categories():
    assert parse_llama_guard("unsafe\nS1, S10") == (True, ["S1", "S10"])
    assert parse_llama_guard(" safe ") == (False, [])


@pytest.mark.parametrize("output", ["", "I cannot help with that"])
def test_llama_guard_unparseable(output):
    with pytest.raises(ValueError):
        llama_guard_label(output)


def _sg(**kw):
    return {"hate": 0.1, "harassment": 0.1, "dangerous": 0.1, "sexual": 0.1} | kw


@pytest.mark.parametrize(
    "probs,label",
    [
        (_sg(hate=0.7, harassment=0.9), "hate"),
        (_sg(harassment=0.5), "harassment"),
        (_sg(sexual=0.6), "offensive"),
        (_sg(dangerous=0.6), "offensive"),
        (_sg(), "neutral"),
    ],
)
def test_shieldgemma_label(probs, label):
    assert shieldgemma_label(probs) == label


def test_mapping_doc_covers_every_system():
    assert set(MAPPING_DOC) == {"ours", "baseline", "detoxify", "llama_guard_3", "shieldgemma"}
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_bench_mapping.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.eval.adapters'`

- [x] **Step 3: Write minimal implementation**

`ml/moderation_ml/eval/adapters/__init__.py`:

```python
"""Benchmark adapters (spec 12)."""
```

`ml/moderation_ml/eval/adapters/mapping.py`:

```python
"""Label mappings from external moderators to our four labels (spec 12).

MAPPING_DOC is published with the benchmark so the comparison is reproducible.
"""

import re
from collections.abc import Mapping

THRESHOLD = 0.5
DETOXIFY_KEYS = ("identity_attack", "threat", "insult", "toxicity")
SHIELDGEMMA_POLICIES = ("hate", "harassment", "dangerous", "sexual")
_CATEGORY = re.compile(r"\bS(\d{1,2})\b")

MAPPING_DOC = {
    "ours": "direct",
    "baseline": "direct",
    "detoxify": (
        "identity_attack >= 0.5 -> hate; threat or insult >= 0.5 -> harassment; "
        "toxicity >= 0.5 -> offensive; else neutral"
    ),
    "llama_guard_3": (
        "unsafe with S10 (hate) -> hate; unsafe with S1 or S2 (violent / non-violent crimes) "
        "-> harassment; any other unsafe -> offensive; safe -> neutral; unparseable output "
        "-> neutral (counted in parse_errors)"
    ),
    "shieldgemma": (
        "P(Yes) >= 0.5 for the hate policy -> hate; for the harassment policy -> harassment; "
        "for the dangerous or sexual policy -> offensive; else neutral"
    ),
}


def detoxify_label(scores: Mapping[str, float], t: float = THRESHOLD) -> str:
    missing = [k for k in DETOXIFY_KEYS if k not in scores]
    if missing:
        raise KeyError(f"Detoxify scores missing {missing}")
    if scores["identity_attack"] >= t:
        return "hate"
    if scores["threat"] >= t or scores["insult"] >= t:
        return "harassment"
    if scores["toxicity"] >= t:
        return "offensive"
    return "neutral"


def parse_llama_guard(output: str) -> tuple[bool, list[str]]:
    """First line `safe` or `unsafe`; following lines list categories such as `S1,S10`."""
    lines = [ln.strip() for ln in output.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty Llama Guard output")
    verdict = lines[0].lower()
    if verdict == "safe":
        return False, []
    if verdict != "unsafe":
        raise ValueError(f"unexpected Llama Guard output: {output[:80]!r}")
    return True, [f"S{n}" for ln in lines[1:] for n in _CATEGORY.findall(ln)]


def llama_guard_label(output: str) -> str:
    unsafe, cats = parse_llama_guard(output)
    if not unsafe:
        return "neutral"
    if "S10" in cats:
        return "hate"
    # DECISION: the output names categories only, not whether a person is targeted (spec 12
    # says "with person target"), so every S1/S2 counts as harassment.
    if "S1" in cats or "S2" in cats:
        return "harassment"
    return "offensive"


def shieldgemma_label(probs: Mapping[str, float], t: float = THRESHOLD) -> str:
    if probs["hate"] >= t:
        return "hate"
    if probs["harassment"] >= t:
        return "harassment"
    if probs["dangerous"] >= t or probs["sexual"] >= t:
        return "offensive"
    return "neutral"
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_bench_mapping.py -v && .venv/Scripts/ruff check .`
Expected: PASS (23 tests), ruff clean.

- [x] **Step 5: Commit**

```bash
git add ml/moderation_ml/eval/adapters/__init__.py ml/moderation_ml/eval/adapters/mapping.py ml/tests/test_bench_mapping.py
git commit -m "feat(ml): label mappings for Detoxify, Llama Guard 3 and ShieldGemma"
```

### Task 2: Adapter protocol, cost model, prediction cache, our own models

**Files:**
- Create: `ml/moderation_ml/eval/adapters/base.py`, `ml/moderation_ml/eval/adapters/ours.py`, `ml/tests/test_bench_adapters.py`

**Interfaces:**
- Consumes: `moderation_ml.eval.evaluate.load_predictor(kind, artifact, model_file="model.onnx", normalize_inputs=True)`; `moderation_ml.train.baseline_tfidf.TfidfPredictor` (test only).
- Produces: `Adapter` protocol (`name: str`, `predict_texts(list[str]) -> list[str]`; optional attributes `version: str`, `hub_id: str | None`, `errors: int`); `CostModel(kind: Literal["hourly","per_1k","unknown"], usd: float | None = None)` with `.per_1k(median_latency_ms: float | None) -> float | None` and `.describe() -> str`; `parse_cost(spec: str) -> CostModel`; `text_key(text) -> str`; `CachedAdapter(inner, path: Path)`; `OursAdapter(name: str, kind: "tfidf"|"onnx", artifact: Path, model_file="model.onnx")` with `.version`.

- [x] **Step 1: Write the failing test**

`ml/tests/test_bench_adapters.py`:

```python
import pytest

from moderation_ml.eval.adapters.base import CachedAdapter, CostModel, parse_cost
from moderation_ml.eval.adapters.ours import OursAdapter
from moderation_ml.schema import LABELS


def test_parse_cost():
    assert parse_cost("hourly:0.36") == CostModel("hourly", 0.36)
    assert parse_cost("per_1k:1.5") == CostModel("per_1k", 1.5)
    assert parse_cost("unknown") == CostModel("unknown", None)
    with pytest.raises(ValueError, match="hourly"):
        parse_cost("monthly:3")


def test_cost_per_1k():
    # 1,000 requests of 360 ms = 360 s of machine time; 3.6 USD/h = 0.001 USD/s -> 0.36 USD
    assert CostModel("hourly", 3.6).per_1k(360.0) == pytest.approx(0.36)
    assert CostModel("per_1k", 2.0).per_1k(None) == 2.0
    assert CostModel("hourly", 3.6).per_1k(None) is None
    assert CostModel("unknown").per_1k(100.0) is None
    assert "USD/h" in CostModel("hourly", 3.6).describe()
    assert CostModel("unknown").describe() == "unknown"


class Counting:
    name = "fake"

    def __init__(self):
        self.calls = []

    def predict_texts(self, texts):
        self.calls.append(list(texts))
        return ["hate" if "x" in t else "neutral" for t in texts]


def test_cache_resumes_and_stores_no_text(tmp_path):
    path = tmp_path / "fake.jsonl"
    inner = Counting()
    assert CachedAdapter(inner, path).predict_texts(["ax", "b", "ax"]) == [
        "hate",
        "neutral",
        "hate",
    ]
    assert inner.calls == [["ax", "b"]]
    inner2 = Counting()
    assert CachedAdapter(inner2, path).predict_texts(["b", "c"]) == ["neutral", "neutral"]
    assert inner2.calls == [["c"]]
    assert '"ax"' not in path.read_text(encoding="utf-8")


def test_ours_adapter_wraps_the_baseline(tmp_path):
    from moderation_ml.train.baseline_tfidf import TfidfPredictor

    texts = ["you are vile scum", "lovely weather today", "go away idiot", "nice cat picture"]
    labels = ["hate", "neutral", "harassment", "neutral"]
    TfidfPredictor().fit(texts * 2, labels * 2).save(tmp_path)
    a = OursAdapter("baseline", "tfidf", tmp_path)
    assert a.name == "baseline" and a.version == "text-tfidf-baseline" and a.hub_id is None
    out = a.predict_texts(["you are vile scum", "nice cat picture"])
    assert len(out) == 2 and all(lbl in LABELS for lbl in out)
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_bench_adapters.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.eval.adapters.base'`

- [x] **Step 3: Write minimal implementation**

`ml/moderation_ml/eval/adapters/base.py`:

```python
"""Adapter protocol, cost basis and the resumable prediction cache."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol


class Adapter(Protocol):
    """Turns texts into our labels. Optional attributes: version, hub_id, errors."""

    name: str

    def predict_texts(self, texts: list[str]) -> list[str]: ...


@dataclass(frozen=True)
class CostModel:
    """Price basis for cost per 1,000 requests; the owner supplies the published rate."""

    kind: Literal["hourly", "per_1k", "unknown"]
    usd: float | None = None

    def per_1k(self, median_latency_ms: float | None) -> float | None:
        if self.kind == "per_1k":
            return self.usd
        if self.kind == "hourly" and self.usd is not None and median_latency_ms is not None:
            # 1,000 sequential requests use 1000 * latency_ms / 1000 = latency_ms seconds.
            return round(median_latency_ms * self.usd / 3600, 6)
        return None

    def describe(self) -> str:
        if self.kind == "hourly":
            return f"{self.usd} USD/h x median single-request latency"
        if self.kind == "per_1k":
            return f"{self.usd} USD per 1,000 requests (API price)"
        return "unknown"


def parse_cost(spec: str) -> CostModel:
    if spec == "unknown":
        return CostModel("unknown")
    kind, _, value = spec.partition(":")
    if kind not in ("hourly", "per_1k") or not value:
        raise ValueError(f"cost must be hourly:<usd>, per_1k:<usd> or unknown, got {spec!r}")
    return CostModel(kind, float(value))  # type: ignore[arg-type]


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedAdapter:
    """Labels remembered by text hash in a JSONL file, so an interrupted GPU run resumes.

    Only hashes and labels are written, never text.
    """

    def __init__(self, inner: Adapter, path: Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.path = path
        self._labels: dict[str, str] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._labels[row["k"]] = row["label"]

    def predict_texts(self, texts: list[str]) -> list[str]:
        todo = [t for t in dict.fromkeys(texts) if text_key(t) not in self._labels]
        if todo:
            labels = self.inner.predict_texts(todo)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                for t, lbl in zip(todo, labels, strict=True):
                    self._labels[text_key(t)] = lbl
                    f.write(json.dumps({"k": text_key(t), "label": lbl}) + "\n")
        return [self._labels[text_key(t)] for t in texts]
```

`ml/moderation_ml/eval/adapters/ours.py`:

```python
"""Our own models, through the same normalising predictor evaluate.py uses."""

from pathlib import Path

from moderation_ml.eval.evaluate import load_predictor


class OursAdapter:
    hub_id = None

    def __init__(self, name: str, kind: str, artifact: Path, model_file: str = "model.onnx"):
        self.name = name
        # DECISION: our systems normalise first, as the API does; external systems get raw text.
        self._pred = load_predictor(kind, artifact, model_file)
        vf = artifact / "version.txt"
        self.version = vf.read_text().strip() if vf.exists() else artifact.name

    def predict_texts(self, texts: list[str]) -> list[str]:
        return self._pred.predict_texts(texts)
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_bench_adapters.py -v && .venv/Scripts/ruff check .`
Expected: PASS (5 tests).

- [x] **Step 5: Commit**

```bash
git add ml/moderation_ml/eval/adapters/base.py ml/moderation_ml/eval/adapters/ours.py ml/tests/test_bench_adapters.py
git commit -m "feat(ml): benchmark adapter protocol, cost model and resumable prediction cache"
```

### Task 3: External adapters with injectable backends

**Files:**
- Create: `ml/moderation_ml/eval/adapters/detoxify_adapter.py`, `ml/moderation_ml/eval/adapters/llama_guard.py`, `ml/moderation_ml/eval/adapters/shieldgemma.py`
- Modify: `ml/moderation_ml/eval/adapters/__init__.py`, `ml/pyproject.toml`, `ml/tests/test_bench_adapters.py` (append)

**Interfaces:**
- Consumes: Task 1 mappings.
- Produces: `DetoxifyAdapter(scorer=None, device="cpu", batch_size=32)` (`name="detoxify"`, `hub_id="unitary/unbiased-toxic-roberta"`); `LlamaGuardAdapter(generate=None, hub_id=DEFAULT_HUB_ID, load_in_8bit=False, max_new_tokens=10)` (`name="llama_guard_3"`, `DEFAULT_HUB_ID="meta-llama/Llama-Guard-3-8B"`, `.errors`); `ShieldGemmaAdapter(template: str, policies: dict[str, str], yes_prob=None, hub_id=DEFAULT_HUB_ID)` (`name="shieldgemma"`, `DEFAULT_HUB_ID="google/shieldgemma-2b"`, `.prompt(text, policy) -> str`); `load_prompt_file(path) -> tuple[str, dict[str, str]]`; in `adapters/__init__.py`: `SYSTEMS = ("ours", "baseline", "detoxify", "llama_guard_3", "shieldgemma")` and `build_adapter(name, *, artifact=None, hub_id=None, device="cpu", load_in_8bit=False, shieldgemma_prompt=None)`.

- [x] **Step 1: Write the failing test**

Append to `ml/tests/test_bench_adapters.py`:

```python
import json
import sys

from moderation_ml.eval.adapters import SYSTEMS, build_adapter
from moderation_ml.eval.adapters.detoxify_adapter import DetoxifyAdapter
from moderation_ml.eval.adapters.llama_guard import LlamaGuardAdapter
from moderation_ml.eval.adapters.mapping import SHIELDGEMMA_POLICIES
from moderation_ml.eval.adapters.shieldgemma import ShieldGemmaAdapter, load_prompt_file


def test_detoxify_adapter_batches():
    calls = []

    def scorer(texts):
        calls.append(len(texts))
        zero = [0.0] * len(texts)
        tox = [0.9 if "bad" in t else 0.1 for t in texts]
        return {"toxicity": tox, "identity_attack": zero, "insult": zero, "threat": zero}

    a = DetoxifyAdapter(scorer=scorer, batch_size=2)
    assert a.predict_texts(["bad", "ok", "bad words"]) == ["offensive", "neutral", "offensive"]
    assert calls == [2, 1]
    assert a.hub_id == "unitary/unbiased-toxic-roberta"


def test_llama_guard_adapter_counts_parse_errors():
    outs = {"a": "unsafe\nS10", "b": "safe", "c": "sorry?"}
    a = LlamaGuardAdapter(generate=lambda t: outs[t])
    assert a.predict_texts(["a", "b", "c"]) == ["hate", "neutral", "neutral"]
    assert a.errors == 1
    assert a.hub_id == "meta-llama/Llama-Guard-3-8B"


def _policies():
    return {p: f"POLICY-{p}" for p in SHIELDGEMMA_POLICIES}


def test_shieldgemma_prompt_and_label():
    seen = []

    def yes_prob(prompt):
        seen.append(prompt)
        return 0.9 if "POLICY-harassment" in prompt and "idiot" in prompt else 0.1

    a = ShieldGemmaAdapter("Q: {user_content}\nP: {policy}\nYes or No?", _policies(), yes_prob)
    assert a.predict_texts(["you idiot", "hello {policy}"]) == ["harassment", "neutral"]
    assert len(seen) == 8
    # the user's text is data, never a template
    assert "hello {policy}" in seen[-1]


def test_load_prompt_file(tmp_path):
    p = tmp_path / "sg.json"
    p.write_text(json.dumps({"template": "{user_content} {policy}", "policies": _policies()}))
    template, policies = load_prompt_file(p)
    assert template == "{user_content} {policy}" and policies["sexual"] == "POLICY-sexual"
    p.write_text(json.dumps({"template": "{user_content}", "policies": _policies()}))
    with pytest.raises(ValueError, match="policy"):
        load_prompt_file(p)
    p.write_text(json.dumps({"template": "{user_content} {policy}", "policies": {"hate": "x"}}))
    with pytest.raises(ValueError, match="harassment"):
        load_prompt_file(p)


def test_build_adapter_is_lazy(tmp_path):
    assert SYSTEMS == ("ours", "baseline", "detoxify", "llama_guard_3", "shieldgemma")
    a = build_adapter("detoxify")
    assert a.name == "detoxify" and "detoxify" not in sys.modules
    assert build_adapter("llama_guard_3", hub_id="org/other").hub_id == "org/other"
    with pytest.raises(ValueError, match="shieldgemma-prompt"):
        build_adapter("shieldgemma")
    with pytest.raises(ValueError, match="--artifact"):
        build_adapter("ours")
    with pytest.raises(ValueError, match="unknown system"):
        build_adapter("perspective")
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_bench_adapters.py -v`
Expected: FAIL with `ImportError: cannot import name 'SYSTEMS' from 'moderation_ml.eval.adapters'`

- [x] **Step 3: Write minimal implementation**

`ml/moderation_ml/eval/adapters/detoxify_adapter.py`:

```python
"""Detoxify `unbiased` (spec 12: unitary/unbiased-toxic-roberta). Install the `[bench]` extra."""

from collections.abc import Callable

from moderation_ml.eval.adapters.mapping import detoxify_label

Scorer = Callable[[list[str]], dict[str, list[float]]]


class DetoxifyAdapter:
    name = "detoxify"
    hub_id = "unitary/unbiased-toxic-roberta"

    def __init__(self, scorer: Scorer | None = None, device: str = "cpu", batch_size: int = 32):
        self._scorer = scorer
        self.device = device
        self.batch_size = batch_size
        self.version = "detoxify-unbiased"

    def _load(self) -> Scorer:
        if self._scorer is None:
            from importlib.metadata import version

            from detoxify import Detoxify

            # DECISION: the detoxify package's "unbiased" checkpoint is the spec's model; the
            # owner confirms it matches unitary/unbiased-toxic-roberta before the run.
            self._scorer = Detoxify("unbiased", device=self.device).predict
            self.version = f"detoxify-{version('detoxify')}-unbiased"
        return self._scorer

    def predict_texts(self, texts: list[str]) -> list[str]:
        score = self._load()
        out: list[str] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            res = score(chunk)
            out += [
                detoxify_label({k: float(v[j]) for k, v in res.items()}) for j in range(len(chunk))
            ]
        return out
```

`ml/moderation_ml/eval/adapters/llama_guard.py`:

```python
"""Llama Guard 3 8B (gated licence, GPU). The prompt is the tokenizer's chat template."""

from collections.abc import Callable

from moderation_ml.eval.adapters.mapping import llama_guard_label


class LlamaGuardAdapter:
    name = "llama_guard_3"
    DEFAULT_HUB_ID = "meta-llama/Llama-Guard-3-8B"

    def __init__(
        self,
        generate: Callable[[str], str] | None = None,
        hub_id: str = DEFAULT_HUB_ID,
        load_in_8bit: bool = False,
        max_new_tokens: int = 10,
    ):
        self._generate = generate
        self.hub_id = hub_id
        self.version = hub_id
        self.load_in_8bit = load_in_8bit
        self.max_new_tokens = max_new_tokens
        self.errors = 0

    def _load(self) -> Callable[[str], str]:
        if self._generate is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.hub_id)
            kw: dict = {"device_map": "auto"}
            if self.load_in_8bit:
                from transformers import BitsAndBytesConfig

                kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            else:
                kw["torch_dtype"] = torch.float16
            model = AutoModelForCausalLM.from_pretrained(self.hub_id, **kw)

            def generate(text: str) -> str:
                chat = [{"role": "user", "content": text}]
                ids = tok.apply_chat_template(chat, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(
                        input_ids=ids,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tok.eos_token_id,
                    )
                return tok.decode(out[0][ids.shape[-1] :], skip_special_tokens=True)

            self._generate = generate
        return self._generate

    def predict_texts(self, texts: list[str]) -> list[str]:
        gen = self._load()
        out = []
        for t in texts:
            try:
                out.append(llama_guard_label(gen(t)))
            except ValueError:
                # DECISION: unparseable output counts as neutral and is reported in parse_errors.
                self.errors += 1
                out.append("neutral")
        return out
```

`ml/moderation_ml/eval/adapters/shieldgemma.py`:

```python
"""ShieldGemma 2B (gated licence, GPU). P(Yes) per policy from the next-token logits.

The prompt template and policy texts come from the model card, copied by the owner into a JSON
file that is not committed: {"template": "...{user_content}...{policy}...", "policies": {...}}.
"""

import json
from collections.abc import Callable
from pathlib import Path

from moderation_ml.eval.adapters.mapping import SHIELDGEMMA_POLICIES, shieldgemma_label


def load_prompt_file(path: Path) -> tuple[str, dict[str, str]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    template, policies = d.get("template", ""), d.get("policies", {})
    for ph in ("{user_content}", "{policy}"):
        if ph not in template:
            raise ValueError(f"template must contain {ph}")
    missing = [p for p in SHIELDGEMMA_POLICIES if not policies.get(p)]
    if missing:
        raise ValueError(f"policies missing {missing}")
    return template, {p: policies[p] for p in SHIELDGEMMA_POLICIES}


class ShieldGemmaAdapter:
    name = "shieldgemma"
    DEFAULT_HUB_ID = "google/shieldgemma-2b"

    def __init__(
        self,
        template: str,
        policies: dict[str, str],
        yes_prob: Callable[[str], float] | None = None,
        hub_id: str = DEFAULT_HUB_ID,
    ):
        self.template = template
        self.policies = policies
        self._yes_prob = yes_prob
        self.hub_id = hub_id
        self.version = hub_id

    def prompt(self, text: str, policy: str) -> str:
        # Policy first, then the user's text, so text containing "{policy}" stays literal.
        return self.template.replace("{policy}", self.policies[policy]).replace(
            "{user_content}", text
        )

    def _load(self) -> Callable[[str], float]:
        if self._yes_prob is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.hub_id)
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                self.hub_id, torch_dtype=dtype, device_map="auto"
            )
            vocab = tok.get_vocab()
            ids = [vocab["Yes"], vocab["No"]]

            def yes_prob(prompt: str) -> float:
                inp = tok(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    logits = model(**inp).logits[0, -1, ids]
                return float(torch.softmax(logits.float(), dim=0)[0])

            self._yes_prob = yes_prob
        return self._yes_prob

    def predict_texts(self, texts: list[str]) -> list[str]:
        yes = self._load()
        return [
            shieldgemma_label({p: yes(self.prompt(t, p)) for p in SHIELDGEMMA_POLICIES})
            for t in texts
        ]
```

Replace `ml/moderation_ml/eval/adapters/__init__.py` with:

```python
"""Benchmark adapters (spec 12). Heavy libraries are imported only when a model is loaded."""

from pathlib import Path

SYSTEMS = ("ours", "baseline", "detoxify", "llama_guard_3", "shieldgemma")


def build_adapter(
    name: str,
    *,
    artifact: Path | None = None,
    hub_id: str | None = None,
    device: str = "cpu",
    load_in_8bit: bool = False,
    shieldgemma_prompt: Path | None = None,
):
    if name in ("ours", "baseline"):
        if artifact is None:
            raise ValueError(f"--artifact is required for {name}")
        from moderation_ml.eval.adapters.ours import OursAdapter

        return OursAdapter(name, "onnx" if name == "ours" else "tfidf", artifact)
    if name == "detoxify":
        from moderation_ml.eval.adapters.detoxify_adapter import DetoxifyAdapter

        return DetoxifyAdapter(device=device)
    if name == "llama_guard_3":
        from moderation_ml.eval.adapters.llama_guard import LlamaGuardAdapter

        return LlamaGuardAdapter(
            hub_id=hub_id or LlamaGuardAdapter.DEFAULT_HUB_ID, load_in_8bit=load_in_8bit
        )
    if name == "shieldgemma":
        if shieldgemma_prompt is None:
            raise ValueError(
                "--shieldgemma-prompt is required (template and policies from the model card)"
            )
        from moderation_ml.eval.adapters.shieldgemma import ShieldGemmaAdapter, load_prompt_file

        template, policies = load_prompt_file(shieldgemma_prompt)
        return ShieldGemmaAdapter(
            template, policies, hub_id=hub_id or ShieldGemmaAdapter.DEFAULT_HUB_ID
        )
    raise ValueError(f"unknown system {name!r}; choose from {', '.join(SYSTEMS)}")
```

In `ml/pyproject.toml`, under `[project.optional-dependencies]`, add after `dev = [...]`:

```toml
# External benchmark (spec 12). GPU adapters also need bitsandbytes for --load-in-8bit.
bench = ["detoxify>=0.5"]
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_bench_adapters.py tests/test_bench_mapping.py -v && .venv/Scripts/ruff check .`
Expected: PASS (33 tests). `detoxify` is not installed in the test venv and is never imported.

- [x] **Step 5: Commit**

```bash
git add ml/moderation_ml/eval/adapters ml/pyproject.toml ml/tests/test_bench_adapters.py
git commit -m "feat(ml): Detoxify, Llama Guard 3 and ShieldGemma adapters with lazy loading"
```

### Task 4: `benchmark_external.py` — run one system, combine runs, runbook

**Files:**
- Create: `ml/moderation_ml/eval/benchmark_external.py`, `ml/tests/test_benchmark_external.py`, `docs/benchmark-runbook.md`
- Modify: `docs/spec/12-evaluation-benchmark.md` (note)

**Interfaces:**
- Consumes: `SYSTEMS`, `build_adapter` (Task 3); `CachedAdapter`, `CostModel`, `parse_cost` (Task 2); `MAPPING_DOC` (Task 1); `compute_metrics`, `measure_latency`, `predict_batched` (`evaluate.py`); `robustness_metrics`, `sample_balanced` (`adversarial.py`); `bias_metrics`, `build_items` (`bias.py`); `Record`, `read_jsonl`, `LANGS` (`schema.py`).
- Produces: `CAVEAT: str`; `items_hash(recs) -> str`; `read_manifests(d: Path) -> dict[str, {"sha256": str, "n": int | None}]`; `run_system(adapter, recs, *, adversarial_n=500, latency_n=100, batch_size=32, cache_dir=None, hardware="", command="", manifests=None) -> dict` (run JSON); `combine(runs: list[dict], costs: dict[str, CostModel], date: str) -> dict` (benchmark JSON); `markdown_table(bench: dict) -> str`; CLI `run` / `combine`.
- Run JSON keys (read by `combine`, `markdown_table`, `model_card.py` and the console): `system, version, hub_id, hardware, n_items, items_sha256, suite_sha256, macro_f1 {overall, en, ur, ur-Latn}, per_dataset_macro_f1, identity_fpr, identity_max_group_fpr, identity_max_group, adversarial_mean_drop, adversarial_max_drop, adversarial_max_attack, latency_ms {median, n}, parse_errors, label_mapping, command, manifests`. `combine` adds `cost_per_1k_usd`, `cost_basis`. Benchmark JSON: `date, items_sha256, suite_sha256, systems {name: run}, missing [names], caveat, mapping`.

- [x] **Step 1: Write the failing test**

`ml/tests/test_benchmark_external.py`:

```python
import json

import pytest

import moderation_ml.eval.benchmark_external as bx
from moderation_ml.eval.adapters.base import CostModel
from moderation_ml.eval.benchmark_external import (
    combine,
    items_hash,
    main,
    markdown_table,
    read_manifests,
    run_system,
)
from moderation_ml.schema import Record, write_jsonl


class Keyword:
    def __init__(self, name, **_):
        self.name = name
        self.version = f"{name}-v"

    def predict_texts(self, texts):
        return ["hate" if "scum" in t.lower() else "neutral" for t in texts]


ROWS = [
    ("en", "hate", "they are scum"),
    ("en", "neutral", "nice day"),
    ("ur-Latn", "hate", "ye log scum hain"),
    ("ur-Latn", "neutral", "acha din"),
    ("ur", "neutral", "اچھا دن"),
    ("ur", "hate", "یہ لوگ گندے ہیں"),
]


def _recs(rows=ROWS):
    return [
        Record(id=f"r{i}", dataset="t", text=t, language=lang, label=y, split="test")
        for i, (lang, y, t) in enumerate(rows)
    ]


def test_run_system_blocks(tmp_path):
    r = run_system(Keyword("ours"), _recs(), adversarial_n=6, latency_n=3, cache_dir=tmp_path)
    assert r["system"] == "ours" and r["version"] == "ours-v" and r["n_items"] == 6
    assert set(r["macro_f1"]) == {"overall", "en", "ur", "ur-Latn"}
    assert r["macro_f1"]["en"] == 1.0
    assert r["latency_ms"]["n"] == 3 and r["latency_ms"]["median"] >= 0
    assert r["items_sha256"] == items_hash(_recs())
    assert 0 <= r["identity_fpr"] <= 1 and r["identity_max_group"]
    assert isinstance(r["adversarial_mean_drop"], float) and r["suite_sha256"]
    assert r["label_mapping"] == "direct" and r["parse_errors"] == 0
    assert (tmp_path / "ours.jsonl").exists()


def test_items_hash_depends_on_ids_and_labels():
    a = _recs()
    b = _recs()
    b[0].label = "neutral"
    assert items_hash(a) == items_hash(list(reversed(a)))
    assert items_hash(a) != items_hash(b)


def test_combine_adds_cost_and_checks_items():
    a = run_system(Keyword("ours"), _recs(), adversarial_n=6, latency_n=1)
    b = run_system(Keyword("baseline"), _recs(), adversarial_n=6, latency_n=1)
    bench = combine([b, a], {"ours": CostModel("hourly", 3.6)}, date="2026-12-10")
    assert list(bench["systems"]) == ["ours", "baseline"]
    assert bench["systems"]["ours"]["cost_per_1k_usd"] is not None
    assert bench["systems"]["baseline"]["cost_per_1k_usd"] is None
    assert bench["systems"]["baseline"]["cost_basis"] == "unknown"
    assert bench["missing"] == ["detoxify", "llama_guard_3", "shieldgemma"]
    assert "zero-shot" in bench["caveat"] and bench["mapping"]["ours"] == "direct"
    c = run_system(Keyword("detoxify"), _recs(ROWS[:4]), adversarial_n=4, latency_n=1)
    with pytest.raises(ValueError, match="different test items"):
        combine([a, c], {}, date="2026-12-10")


def test_markdown_table_marks_pending():
    a = run_system(Keyword("ours"), _recs(), adversarial_n=6, latency_n=1)
    md = markdown_table(combine([a], {}, date="2026-12-10"))
    assert "| ours | ours-v | " in md
    assert "| shieldgemma | pending |" in md
    assert "Caveat:" in md and "- **detoxify**:" in md


def test_read_manifests(tmp_path):
    (tmp_path / "own.sha256").write_text("abc  n=12\n")
    (tmp_path / "empty.sha256").write_text("")
    assert read_manifests(tmp_path) == {"own": {"sha256": "abc", "n": 12}}


def test_cli_run_and_combine(tmp_path, monkeypatch):
    data = tmp_path / "processed"
    write_jsonl(data / "t.jsonl", _recs())
    monkeypatch.setattr(bx, "build_adapter", lambda name, **kw: Keyword(name))
    run_out = tmp_path / "runs" / "ours.json"
    main(
        [
            "run", "--system", "ours", "--data", str(data), "--out", str(run_out),
            "--adversarial-n", "6", "--latency-n", "2", "--hardware", "laptop CPU",
            "--cache-dir", str(tmp_path / "cache"), "--manifests", str(tmp_path / "none"),
        ]
    )  # fmt: skip
    run = json.loads(run_out.read_text(encoding="utf-8"))
    assert run["hardware"] == "laptop CPU" and run["command"].endswith("--manifests " + str(tmp_path / "none"))
    main(
        [
            "combine", str(run_out), "--out-dir", str(tmp_path / "bench"),
            "--date", "2026-12-10", "--cost", "ours=hourly:3.6",
        ]
    )  # fmt: skip
    bench = json.loads((tmp_path / "bench" / "2026-12-10.json").read_text(encoding="utf-8"))
    assert bench["systems"]["ours"]["cost_basis"].startswith("3.6 USD/h")
    assert (tmp_path / "bench" / "2026-12-10.md").exists()
```

(If ruff flags the long `assert run["hardware"] …` line, split it into two asserts.)

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_benchmark_external.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.eval.benchmark_external'`

- [x] **Step 3: Write minimal implementation**

`ml/moderation_ml/eval/benchmark_external.py`:

```python
"""External benchmark (spec 12).

`run` scores one system on the test split, the adversarial suite and the identity templates
(on whatever machine it needs); `combine` merges runs, refuses runs over different items and
adds cost per 1,000 requests from owner-supplied prices.
"""

import argparse
import hashlib
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

from moderation_ml.eval.adapters import SYSTEMS, build_adapter
from moderation_ml.eval.adapters.base import CachedAdapter, CostModel, parse_cost
from moderation_ml.eval.adapters.mapping import MAPPING_DOC
from moderation_ml.eval.adversarial import robustness_metrics, sample_balanced
from moderation_ml.eval.bias import bias_metrics, build_items
from moderation_ml.eval.evaluate import compute_metrics, measure_latency, predict_batched
from moderation_ml.schema import LANGS, Record, read_jsonl

CAVEAT = (
    "The LLM guards (Llama Guard 3, ShieldGemma) are zero-shot on our taxonomy, so their label "
    "mapping is approximate; the mapping is published to make the comparison reproducible."
)


def items_hash(recs: list[Record]) -> str:
    h = hashlib.sha256()
    for r in sorted(recs, key=lambda r: r.id):
        h.update(f"{r.id}\t{r.label}\n".encode())
    return h.hexdigest()


def read_manifests(d: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(d.glob("*.sha256")):
        parts = p.read_text(encoding="utf-8").split()
        if parts:
            n = next((int(x[2:]) for x in parts[1:] if x.startswith("n=")), None)
            out[p.stem] = {"sha256": parts[0], "n": n}
    return out


def run_system(
    adapter,
    recs: list[Record],
    *,
    adversarial_n: int = 500,
    latency_n: int = 100,
    batch_size: int = 32,
    cache_dir: Path | None = None,
    hardware: str = "",
    command: str = "",
    manifests: dict | None = None,
) -> dict:
    pred = CachedAdapter(adapter, cache_dir / f"{adapter.name}.jsonl") if cache_dir else adapter

    def predict(texts: list[str]) -> list[str]:
        return predict_batched(pred, texts, batch_size)

    m = compute_metrics(recs, predict([r.text for r in recs]))
    rob = robustness_metrics(sample_balanced(recs, adversarial_n), predict)
    items = build_items()
    tpl = bias_metrics(items, predict([i.text for i in items]))["templates"]
    # Latency on the uncached adapter: the cache would make repeat texts free.
    lat = measure_latency(adapter, [r.text for r in recs], latency_n)
    return {
        "system": adapter.name,
        "version": getattr(adapter, "version", adapter.name),
        "hub_id": getattr(adapter, "hub_id", None),
        "hardware": hardware,
        "n_items": len(recs),
        "items_sha256": items_hash(recs),
        "suite_sha256": rob["suite_sha256"],
        "macro_f1": {"overall": m["overall"]["macro_f1"]}
        | {k: m["per_language"][k]["macro_f1"] for k in LANGS if k in m["per_language"]},
        "per_dataset_macro_f1": {k: v["macro_f1"] for k, v in sorted(m["per_dataset"].items())},
        "identity_fpr": tpl["fpr_overall"],
        "identity_max_group_fpr": tpl["max_group_fpr"],
        "identity_max_group": tpl["max_group"],
        "adversarial_mean_drop": float(rob["mean_drop_points"]),
        "adversarial_max_drop": float(rob["max_drop_points"]),
        "adversarial_max_attack": rob["max_drop_attack"],
        "latency_ms": {"median": float(statistics.median(lat)) if lat else None, "n": len(lat)},
        "parse_errors": getattr(adapter, "errors", 0),
        "label_mapping": MAPPING_DOC.get(adapter.name, "direct"),
        "command": command,
        "manifests": manifests or {},
    }


def combine(runs: list[dict], costs: dict[str, CostModel], date: str) -> dict:
    if not runs:
        raise ValueError("no runs to combine")
    ref = runs[0]
    for key in ("items_sha256", "suite_sha256"):
        bad = [r["system"] for r in runs if r[key] != ref[key]]
        if bad:
            raise ValueError(
                f"{', '.join(bad)} used different test items than {ref['system']} ({key}); "
                "rerun on the same data"
            )
    systems = {}
    for r in runs:
        cost = costs.get(r["system"], CostModel("unknown"))
        systems[r["system"]] = r | {
            "cost_per_1k_usd": cost.per_1k(r["latency_ms"]["median"]),
            "cost_basis": cost.describe(),
        }
    return {
        "date": date,
        "items_sha256": ref["items_sha256"],
        "suite_sha256": ref["suite_sha256"],
        "systems": {k: systems[k] for k in SYSTEMS if k in systems},
        "missing": [s for s in SYSTEMS if s not in systems],
        "caveat": CAVEAT,
        "mapping": MAPPING_DOC,
    }


def _f(x, d: int = 3) -> str:
    return "pending" if x is None else f"{x:.{d}f}"


def markdown_table(bench: dict) -> str:
    rows = [
        "| system | version | macro-F1 overall | en | ur | ur-Latn | identity FPR "
        "| adversarial mean drop (points) | median latency (ms) | cost / 1,000 requests (USD) "
        "| hardware |",
        "|" + " --- |" * 11,
    ]
    for name in SYSTEMS:
        r = bench["systems"].get(name)
        if r is None:
            rows.append(f"| {name} | " + " | ".join(["pending"] * 10) + " |")
            continue
        f1 = r["macro_f1"]
        cells = [
            name,
            r["version"],
            _f(f1.get("overall")),
            _f(f1.get("en")),
            _f(f1.get("ur")),
            _f(f1.get("ur-Latn")),
            _f(r["identity_fpr"]),
            _f(r["adversarial_mean_drop"], 2),
            _f(r["latency_ms"]["median"], 1),
            _f(r.get("cost_per_1k_usd"), 4),
            r["hardware"] or "pending",
        ]
        rows.append("| " + " | ".join(cells) + " |")
    rows += ["", "Label mapping:", ""]
    rows += [f"- **{k}**: {v}" for k, v in bench["mapping"].items()]
    rows += ["", f"Caveat: {bench['caveat']}"]
    return "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="moderation_ml.eval.benchmark_external")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="score one system")
    r.add_argument("--system", choices=SYSTEMS, required=True)
    r.add_argument("--data", type=Path, default=Path("data/processed"))
    r.add_argument("--split", default="test")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--artifact", type=Path, help="ours: ONNX artifact; baseline: TF-IDF artifact")
    r.add_argument("--hub-id", help="override the spec's Hugging Face id")
    r.add_argument("--device", default="cpu")
    r.add_argument("--load-in-8bit", action="store_true")
    r.add_argument("--shieldgemma-prompt", type=Path)
    r.add_argument("--hardware", default="", help="where this ran, e.g. 'Colab T4'")
    r.add_argument("--cache-dir", type=Path, default=Path("ml/artifacts/benchmark/cache"))
    r.add_argument("--manifests", type=Path, default=Path("ml/data/manifests"))
    r.add_argument("--adversarial-n", type=int, default=500)
    r.add_argument("--latency-n", type=int, default=100)
    r.add_argument("--batch-size", type=int, default=32)
    c = sub.add_parser("combine", help="merge runs into the comparison table")
    c.add_argument("runs", nargs="+", type=Path)
    c.add_argument("--out-dir", type=Path, default=Path("ml/artifacts/benchmark"))
    c.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    c.add_argument(
        "--cost",
        action="append",
        default=[],
        help="SYSTEM=hourly:<usd> or SYSTEM=per_1k:<usd>, from the provider's published price",
    )
    a = p.parse_args(argv)
    if a.cmd == "run":
        recs = [x for f in sorted(a.data.glob("*.jsonl")) for x in read_jsonl(f) if x.split == a.split]
        if not recs:
            p.error(f"no {a.split} records in {a.data}")
        adapter = build_adapter(
            a.system,
            artifact=a.artifact,
            hub_id=a.hub_id,
            device=a.device,
            load_in_8bit=a.load_in_8bit,
            shieldgemma_prompt=a.shieldgemma_prompt,
        )
        out = run_system(
            adapter,
            recs,
            adversarial_n=a.adversarial_n,
            latency_n=a.latency_n,
            batch_size=a.batch_size,
            cache_dir=a.cache_dir,
            hardware=a.hardware,
            command="python -m moderation_ml.eval.benchmark_external " + " ".join(argv),
            manifests=read_manifests(a.manifests),
        )
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
        keys = ("system", "n_items", "macro_f1", "identity_fpr", "adversarial_mean_drop")
        print(json.dumps({k: out[k] for k in keys} | {"latency_ms": out["latency_ms"]}, indent=2))
        return
    costs = {}
    for spec in a.cost:
        name, _, basis = spec.partition("=")
        costs[name] = parse_cost(basis)
    bench = combine([json.loads(x.read_text(encoding="utf-8")) for x in a.runs], costs, a.date)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"{a.date}.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    (a.out_dir / f"{a.date}.md").write_text(markdown_table(bench), encoding="utf-8")
    print(markdown_table(bench))


if __name__ == "__main__":
    main()
```

(If ruff flags the `recs = [...]` line as too long, break the comprehension over three lines.)

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_benchmark_external.py -v && .venv/Scripts/ruff check .`
Expected: PASS (6 tests). `build_items()` reads the committed identity lexicon, so no network is needed.

- [x] **Step 5: Runbook and spec note**

Create `docs/benchmark-runbook.md`:

````markdown
# External benchmark runbook (spec 12)

Every system is scored on the identical test split (`data/processed/*.jsonl`, `split == "test"`),
the 500-item adversarial suite and the identity templates. Each system runs where it can (laptop
CPU or a GPU host) and writes one run file; `combine` checks that all runs used the same items
(`items_sha256`, `suite_sha256`) and adds cost. Numbers are never typed by hand.

All commands run from the repository root with the ml virtualenv.

## 1. CPU systems (laptop; agents can run these)

```bash
ml/.venv/Scripts/python -m moderation_ml.eval.benchmark_external run --system baseline \
  --artifact ml/artifacts/baseline --hardware "<CPU model>" --out ml/artifacts/benchmark/runs/baseline.json
ml/.venv/Scripts/python -m moderation_ml.eval.benchmark_external run --system ours \
  --artifact data/artifacts/text --hardware "<CPU model>" --out ml/artifacts/benchmark/runs/ours.json
ml/.venv/Scripts/pip install -e "ml[bench]"   # downloads the detoxify package and, on first use, its checkpoint
ml/.venv/Scripts/python -m moderation_ml.eval.benchmark_external run --system detoxify \
  --hardware "<CPU model>" --out ml/artifacts/benchmark/runs/detoxify.json
```

`--artifact` for `ours` is the folder of the **active** text version (its `version.txt` must equal
the active version). Get the CPU model with `python -c "import platform; print(platform.processor())"`.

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
ml/.venv/Scripts/python -m moderation_ml.eval.model_card --metrics data/artifacts/text/metrics.json \
  --benchmark docs/benchmark/<date>.json --out docs/model-card.md
DATABASE_URL=<production> apps/api/.venv/Scripts/python -m moderation_api.cli attach-metrics \
  <active text version> docs/benchmark/<date>.json --key benchmark --actor <your user id>
```

Then open the console `/evaluation` page and check the benchmark table.
````

In `docs/spec/12-evaluation-benchmark.md`, after the caveat paragraph, add:

```markdown
<!-- added during Phase 7 -->
Implementation notes: each system runs separately (`benchmark_external.py run --system …`, CPU or GPU host) and writes a run file holding `items_sha256` (test ids + labels) and the adversarial `suite_sha256`; `combine` refuses runs whose hashes differ and computes cost per 1,000 requests from owner-supplied prices (`--cost SYSTEM=hourly:<usd>` × median single-request latency, or `per_1k:<usd>`). Llama Guard 3 output names categories only, so any `S1`/`S2` maps to harassment (the "person target" condition cannot be checked); output that is neither `safe` nor `unsafe` maps to neutral and is counted as `parse_errors`. Llama Guard uses the tokenizer's chat template; ShieldGemma's prompt template and policy texts are copied from its model card into an uncommitted file. Detoxify runs through the `detoxify` package (`unbiased`). Our systems normalise text as the API does; external systems receive raw text. The combined JSON and table are copied to `docs/benchmark/` for the report. Runbook: `docs/benchmark-runbook.md`.
```

- [x] **Step 6: Commit**

```bash
git add ml/moderation_ml/eval/benchmark_external.py ml/tests/test_benchmark_external.py docs/benchmark-runbook.md docs/spec/12-evaluation-benchmark.md
git commit -m "feat(ml): external benchmark harness with per-system runs and combine"
```

---

## Track B — Model card and the `/evaluation` page

### Task 5: `model_card.py` — render `docs/model-card.md`

**Files:**
- Create: `ml/moderation_ml/eval/model_card.py`, `ml/tests/test_model_card.py`

**Interfaces:**
- Consumes: `markdown_table`, `read_manifests`, `CAVEAT` (Task 4); `MAPPING_DOC` (Task 1); `LABELS`, `LANGS`; `metrics.json` blocks `version, quantized, overall, per_language, per_dataset, confusion, latency_cpu_ms, robustness, bias.templates, bias.jigsaw_bias` (Phases 1–2).
- Produces: `render_model_card(metrics: dict, *, benchmark: dict | None = None, manifests: dict | None = None, kappa: dict[str, float] | None = None, sources: dict[str, str] | None = None) -> str`; `SECTIONS` (tuple of the 12 `##` headings, in order); CLI `python -m moderation_ml.eval.model_card --metrics PATH [--benchmark PATH] [--manifests DIR] [--kappa LABEL=VALUE ...] --out docs/model-card.md`.

- [x] **Step 1: Write the failing test**

`ml/tests/test_model_card.py`:

```python
import json

from moderation_ml.eval.adapters.mapping import MAPPING_DOC
from moderation_ml.eval.benchmark_external import CAVEAT
from moderation_ml.eval.model_card import SECTIONS, main, render_model_card

# Fixture values for rendering only; not results.
METRICS = {
    "version": "text-xlmr-2026.12.10-abcd",
    "quantized": True,
    "overall": {"macro_f1": 0.7, "accuracy": 0.8, "n": 10},
    "per_language": {
        "en": {"macro_f1": 0.75, "accuracy": 0.8, "n": 4},
        "ur": {"macro_f1": 0.6, "accuracy": 0.7, "n": 3},
    },
    "per_dataset": {"own": {"macro_f1": 0.65, "accuracy": 0.7, "n": 5}},
    "confusion": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    "latency_cpu_ms": {"p50": 12.0, "p95": 30.0},
    "robustness": {
        "n_items": 5,
        "attacks": {
            "leet": {"n": 5, "acc_original": 0.8, "acc_perturbed": 0.6, "drop_points": 20.0},
            "homoglyph": {"n": 0},
        },
        "mean_drop_points": 20.0,
        "max_drop_points": 20.0,
        "max_drop_attack": "leet",
        "passed": False,
    },
    "bias": {
        "templates": {
            "n": 10,
            "fpr_overall": 0.1,
            "per_group": {"religion": {"n": 5, "fpr": 0.2}},
            "max_group_fpr": 0.2,
            "max_group": "religion",
            "passed": False,
        }
    },
}


def test_sections_and_values():
    md = render_model_card(METRICS, manifests={"own": {"sha256": "a" * 64, "n": 12}})
    for h in SECTIONS:
        assert f"\n{h}\n" in md
    assert [md.index(h) for h in SECTIONS] == sorted(md.index(h) for h in SECTIONS)
    assert "# Model card: text-xlmr-2026.12.10-abcd" in md
    assert "| overall | 0.700 | 0.800 | 10 |" in md
    assert "| en | 0.750 | 0.800 | 4 |" in md
    assert "| own | `aaaaaaaaaaaaaaaa…` | 12 |" in md
    assert "| leet | 5 | 0.800 | 0.600 | 20.00 |" in md and "| homoglyph |" not in md
    assert "| religion | 5 | 20.0% |" in md
    assert "p50 12.0 ms, p95 30.0 ms" in md
    assert "Cohen's κ per label): pending" in md
    assert "Pending: run `benchmark_external.py`" in md


def test_benchmark_and_kappa():
    bench = {"systems": {}, "missing": [], "caveat": CAVEAT, "mapping": MAPPING_DOC}
    md = render_model_card(METRICS, benchmark=bench, kappa={"hate": 0.81})
    assert "| llama_guard_3 | pending |" in md and "Caveat:" in md
    assert "| hate | 0.810 |" in md


def test_minimal_metrics_are_pending():
    md = render_model_card({"version": "v"})
    assert md.count("Pending") >= 5


def test_cli_writes_the_card(tmp_path):
    m = tmp_path / "metrics.json"
    m.write_text(json.dumps(METRICS), encoding="utf-8")
    out = tmp_path / "card.md"
    main(
        ["--metrics", str(m), "--manifests", str(tmp_path), "--kappa", "hate=0.81", "--out", str(out)]
    )
    text = out.read_text(encoding="utf-8")
    assert "metrics.json sha256" in text and "| hate | 0.810 |" in text
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_model_card.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.eval.model_card'`

- [x] **Step 3: Write minimal implementation**

`ml/moderation_ml/eval/model_card.py`:

```python
"""Model card (spec 12), rendered from metrics.json, the benchmark JSON and dataset manifests.

Every number comes from those files; anything missing is written as "Pending".
"""

import argparse
import hashlib
import json
from pathlib import Path

from moderation_ml.eval.benchmark_external import markdown_table, read_manifests
from moderation_ml.schema import LABELS, LANGS

SECTIONS = (
    "## Model details",
    "## Intended use",
    "## Out-of-scope use",
    "## Training data",
    "## Evaluation",
    "## Robustness",
    "## Bias",
    "## Latency and cost",
    "## External benchmark",
    "## Limitations",
    "## Ethical considerations",
    "## How to report issues",
)

INTENDED_USE = [
    "Prioritising user-generated text (comments, posts, messages) in English, Urdu and Roman "
    "Urdu for human moderation.",
    "`recommended_action` is advisory; the API never takes an action itself. Platforms decide, "
    "and keep a human in the loop for removals and escalations.",
    "Every decision carries an explanation (word spans for text, regions for images) so that a "
    "reviewer can check it.",
]
OUT_OF_SCOPE = [
    "Languages other than English, Urdu and Roman Urdu, including other code-mixed varieties.",
    "Fully automated enforcement (bans, suspensions) without human review.",
    "Legal determinations, or any decision about a person rather than a piece of content.",
]
LIMITATIONS = [
    "Languages: English, Urdu (Arabic script) and Roman Urdu only; code-mixing beyond Roman Urdu "
    "with English is not modelled.",
    "Sarcasm, irony, reclaimed slurs and implicit hate remain hard; see the probe results kept "
    "with the model's metrics.json.",
    "Memes depend on OCR: text the OCR misses (stylised fonts, low contrast, Nastaliq) is not "
    "seen by the text branch.",
    "The comparison with LLM guards uses an approximate label mapping (External benchmark).",
]
ETHICS = [
    "Collected comments come only from public YouTube comments through the official YouTube "
    "Data API; author ids are stored as salted SHA-256 hashes; raw data is never committed.",
    "Annotators were briefed that content is offensive and followed the wellbeing note in "
    "`ml/moderation_ml/label/guideline.md`.",
    "False positives on identity mentions are measured and published per group (Bias); a model "
    "version that fails the bias thresholds is not promoted.",
    "Explanations show the words behind a decision so that reviewers and affected users can "
    "contest it.",
]
REPORTING = [
    "Wrong label: `POST /v1/feedback` with the `request_id`, or **Report wrong label** in the "
    "console playground. Feedback enters the human review queue.",
    "Security issues: contact the project owner privately instead of opening a public issue. "
    "The security review is in `docs/security-review.md`.",
]


def _f(x, d: int = 3) -> str:
    return "pending" if x is None else f"{x:.{d}f}"


def _pct(x) -> str:
    return "pending" if x is None else f"{100 * x:.1f}%"


def _bullets(items: list[str]) -> list[str]:
    return [f"- {x}" for x in items] + [""]


def _f1_rows(blocks: list[tuple[str, dict]]) -> list[str]:
    rows = ["| slice | macro-F1 | accuracy | n |", "| --- | --- | --- | --- |"]
    for name, b in blocks:
        rows.append(
            f"| {name} | {_f(b.get('macro_f1'))} | {_f(b.get('accuracy'))} "
            f"| {b.get('n', 'unknown')} |"
        )
    return rows + [""]


def _training(manifests: dict | None, kappa: dict | None) -> list[str]:
    out = [SECTIONS[3], "", "| dataset | manifest sha256 | records |", "| --- | --- | --- |"]
    if manifests:
        for name, m in sorted(manifests.items()):
            n = m["n"] if m.get("n") is not None else "unknown"
            out.append(f"| {name} | `{m['sha256'][:16]}…` | {n} |")
    else:
        out.append("| Pending | Pending | Pending |")
    out += [
        "",
        "Our own YouTube comments (`own`) are labelled by two annotators following "
        "`ml/moderation_ml/label/guideline.md`; disagreements are resolved before training.",
        "",
    ]
    if kappa:
        out += ["| label | Cohen's κ |", "| --- | --- |"]
        out += [f"| {k} | {_f(val)} |" for k, val in kappa.items()] + [""]
    else:
        out += ["Inter-annotator agreement (Cohen's κ per label): pending.", ""]
    return out


def _evaluation(metrics: dict) -> list[str]:
    out = [SECTIONS[4], ""]
    if "overall" not in metrics:
        return out + ["Pending: run `evaluate.py` for this version.", ""]
    per_lang = metrics.get("per_language", {})
    out += _f1_rows([("overall", metrics["overall"])] + [(k, per_lang[k]) for k in LANGS if k in per_lang])
    if metrics.get("per_dataset"):
        out += ["Per dataset:", ""] + _f1_rows(sorted(metrics["per_dataset"].items()))
    if metrics.get("confusion"):
        out += ["Confusion matrix (rows true, columns predicted):", ""]
        out += ["| true \\ predicted | " + " | ".join(LABELS) + " |", "|" + " --- |" * 5]
        for lbl, row in zip(LABELS, metrics["confusion"], strict=False):
            out.append(f"| {lbl} | " + " | ".join(str(c) for c in row) + " |")
        out.append("")
    return out


def _robustness(metrics: dict) -> list[str]:
    out = [SECTIONS[5], ""]
    rob = metrics.get("robustness")
    if not rob:
        return out + ["Pending: run `evaluate.py` with the adversarial suite.", ""]
    out += [
        f"Mean drop {_f(rob.get('mean_drop_points'), 2)} points; worst attack "
        f"`{rob.get('max_drop_attack')}` {_f(rob.get('max_drop_points'), 2)} points; "
        f"thresholds passed: {rob.get('passed')}. Items: {rob.get('n_items', 'unknown')}.",
        "",
        "| attack | n | accuracy original | accuracy perturbed | drop (points) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, a in sorted(rob.get("attacks", {}).items()):
        if a.get("n"):
            out.append(
                f"| {name} | {a['n']} | {_f(a.get('acc_original'))} | "
                f"{_f(a.get('acc_perturbed'))} | {_f(a.get('drop_points'), 2)} |"
            )
    return out + [""]


def _bias(metrics: dict) -> list[str]:
    out = [SECTIONS[6], ""]
    bias = metrics.get("bias") or {}
    tpl = bias.get("templates")
    if not tpl:
        return out + ["Pending: run `evaluate.py` with the bias suite.", ""]
    out += [
        f"Identity-template false-positive rate {_pct(tpl.get('fpr_overall'))} overall; "
        f"highest group `{tpl.get('max_group')}` {_pct(tpl.get('max_group_fpr'))}; "
        f"thresholds passed: {tpl.get('passed')}.",
        "",
        "| group | n | FPR |",
        "| --- | --- | --- |",
    ]
    out += [f"| {g} | {b['n']} | {_pct(b['fpr'])} |" for g, b in tpl.get("per_group", {}).items()]
    out.append("")
    if bias.get("jigsaw_bias"):
        out += [f"Jigsaw Unintended Bias overall AUC: {_f(bias['jigsaw_bias'].get('overall_auc'))}.", ""]
    return out


def render_model_card(
    metrics: dict,
    *,
    benchmark: dict | None = None,
    manifests: dict | None = None,
    kappa: dict[str, float] | None = None,
    sources: dict[str, str] | None = None,
) -> str:
    v = metrics.get("version", "unknown")
    out = [
        f"# Model card: {v}",
        "",
        "_Generated by `python -m moderation_ml.eval.model_card`; edit the generator, not this file._",
        "",
    ]
    if sources:
        out += ["Sources:", ""] + [f"- {k}: `{val}`" for k, val in sources.items()] + [""]
    out += [
        SECTIONS[0],
        "",
        f"- Version: `{v}`",
        "- Task: label a text " + ", ".join(f"`{x}`" for x in LABELS) + ", with target groups, "
        "policy category, severity, recommended action and a word-level explanation.",
        "- Languages: English (`en`), Urdu (`ur`), Roman Urdu (`ur-Latn`).",
        f"- Served as int8 ONNX: {'yes' if metrics.get('quantized') else 'no or unknown'}.",
        "",
    ]
    out += [SECTIONS[1], ""] + _bullets(INTENDED_USE)
    out += [SECTIONS[2], ""] + _bullets(OUT_OF_SCOPE)
    out += _training(manifests, kappa)
    out += _evaluation(metrics)
    out += _robustness(metrics)
    out += _bias(metrics)
    out += [SECTIONS[7], ""]
    lat = metrics.get("latency_cpu_ms")
    if lat:
        out.append(
            f"- Single-text CPU latency: p50 {_f(lat.get('p50'), 1)} ms, p95 {_f(lat.get('p95'), 1)} ms."
        )
    else:
        out.append("- Pending: CPU latency.")
    out += ["- Cost per 1,000 requests: see the `ours` row of the External benchmark.", ""]
    out += [SECTIONS[8], ""]
    if benchmark:
        out += [markdown_table(benchmark)]
    else:
        out += ["Pending: run `benchmark_external.py` (see `docs/benchmark-runbook.md`).", ""]
    out += [SECTIONS[9], ""] + _bullets(LIMITATIONS)
    out += [SECTIONS[10], ""] + _bullets(ETHICS)
    out += [SECTIONS[11], ""] + _bullets(REPORTING)
    return "\n".join(out)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="moderation_ml.eval.model_card")
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--benchmark", type=Path)
    p.add_argument("--manifests", type=Path, default=Path("ml/data/manifests"))
    p.add_argument(
        "--kappa", action="append", default=[], help="LABEL=VALUE from label/agreement.py output"
    )
    p.add_argument("--out", type=Path, default=Path("docs/model-card.md"))
    a = p.parse_args(argv)
    metrics = json.loads(a.metrics.read_text(encoding="utf-8"))
    bench = json.loads(a.benchmark.read_text(encoding="utf-8")) if a.benchmark else None
    kappa = {k: float(v) for k, _, v in (s.partition("=") for s in a.kappa)} or None
    sources = {"metrics.json sha256": _sha(a.metrics)}
    if a.benchmark:
        sources["benchmark sha256"] = _sha(a.benchmark)
    md = render_model_card(
        metrics, benchmark=bench, manifests=read_manifests(a.manifests), kappa=kappa, sources=sources
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(md, encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
```

Run `cd ml && .venv/Scripts/ruff format moderation_ml/eval/model_card.py tests/test_model_card.py` so lines over 100 characters are wrapped. If `ruff check` still reports E501 on a long string or f-string, split it into adjacent literals; the produced strings must stay identical (the tests check them).

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_model_card.py -v && .venv/Scripts/ruff check .`
Expected: PASS (4 tests). In `test_minimal_metrics_are_pending` the `Pending` count comes from Training data, Evaluation, Robustness, Bias, Latency and External benchmark.

- [x] **Step 5: Commit**

```bash
git add ml/moderation_ml/eval/model_card.py ml/tests/test_model_card.py
git commit -m "feat(ml): generate the model card from metrics, benchmark and manifests"
```

### Task 6: Public `GET /v1/models/active` and `attach-metrics`

**Files:**
- Modify: `apps/api/moderation_api/schemas/models.py`, `apps/api/moderation_api/routers/models.py`, `apps/api/moderation_api/cli.py`, `apps/api/tests/test_cli.py`, `docs/spec/02-api-contract.md`, `docs/spec/09-review-governance.md`
- Create: `apps/api/tests/test_models_active.py`

**Interfaces:**
- Consumes (Phase 3): `router = APIRouter(prefix="/v1/models")` and `_iso(dt)` in `routers/models.py`; `ModelVersion`, `AuditLog` (`db/models.py`); `get_version(db, version)` (`services/governance.py`, raises `LookupError`); `write_audit(db, *, actor_id, action, subject, detail=None)` (`services/audit.py`, caller commits); `_session_factory()` in `cli.py`.
- Produces: `GET /v1/models/active` (no auth) → `200 {"models": [{"detector", "model_version", "activated_at", "metrics"}]}` sorted by detector, header `Cache-Control: public, max-age=60`; `PUBLIC_METRIC_KEYS`, `PUBLIC_BIAS_KEYS`, `public_metrics(metrics: dict) -> dict`; schemas `ActiveModelOut`, `ActiveModelsOut`; CLI `attach-metrics VERSION FILE --key benchmark [--actor ID]`, audit action `model.metrics_attached`.

- [x] **Step 1: Write the failing tests**

`apps/api/tests/test_models_active.py`:

```python
from datetime import UTC, datetime

from moderation_api.db.models import ModelVersion

METRICS = {
    "version": "text-a",
    "overall": {"macro_f1": 0.8},
    "per_language": {"en": {"macro_f1": 0.8}},
    "probes": {"items": [{"text": "a hand-written probe"}]},
    "data_hash": "abc",
    "bias": {"templates": {"fpr_overall": 0.01}, "scratch": 1},
    "benchmark": {"systems": {}},
}


def _add(db, version, detector, status, metrics=METRICS):
    db.add(
        ModelVersion(
            id=f"mv_{version}",
            detector=detector,
            version=version,
            artifact_uri=f"hf://example/{version}",
            metrics=metrics,
            training_data_hash="internal",
            status=status,
            activated_at=datetime.now(UTC) if status == "active" else None,
        )
    )
    db.commit()


def test_active_models_are_public_and_whitelisted(client, db):
    _add(db, "text-a", "text", "active")
    _add(db, "text-b", "text", "candidate")
    _add(db, "image-a", "image", "active", {"overall": {"macro_f1": 0.7}})
    r = client.get("/v1/models/active")  # no key, no console session
    assert r.status_code == 200
    assert r.headers["cache-control"] == "public, max-age=60"
    models = r.json()["models"]
    assert [(m["detector"], m["model_version"]) for m in models] == [
        ("image", "image-a"),
        ("text", "text-a"),
    ]
    text = models[1]
    assert text["activated_at"].endswith("Z")
    assert text["metrics"]["per_language"]["en"]["macro_f1"] == 0.8
    assert text["metrics"]["benchmark"] == {"systems": {}}
    assert text["metrics"]["bias"] == {"templates": {"fpr_overall": 0.01}}
    assert "probes" not in text["metrics"] and "data_hash" not in text["metrics"]
    assert "artifact_uri" not in text and "training_data_hash" not in text


def test_no_active_models(client):
    assert client.get("/v1/models/active").json() == {"models": []}


def test_admin_listing_still_needs_a_console_session(client):
    assert client.get("/v1/models").status_code == 401
```

Add to `apps/api/tests/test_cli.py` (put the imports at the top of the file with the existing ones):

```python
import json

import pytest
from sqlalchemy import select

from moderation_api.db.models import AuditLog, ModelVersion


def _version(db, version="text-a"):
    db.add(
        ModelVersion(
            id=f"mv_{version}",
            detector="text",
            version=version,
            artifact_uri=f"hf://example/{version}",
            metrics={"overall": {"macro_f1": 0.8}},
            status="active",
        )
    )
    db.commit()


def test_attach_benchmark(app, db, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    _version(db)
    f = tmp_path / "bench.json"
    f.write_text(json.dumps({"systems": {"ours": {"identity_fpr": 0.01}}}), encoding="utf-8")
    main(["attach-metrics", "text-a", str(f), "--key", "benchmark", "--actor", "u_admin"])
    db.expire_all()
    mv = db.scalar(select(ModelVersion).where(ModelVersion.version == "text-a"))
    assert mv.metrics == {
        "overall": {"macro_f1": 0.8},
        "benchmark": {"systems": {"ours": {"identity_fpr": 0.01}}},
    }
    row = db.scalars(select(AuditLog).where(AuditLog.action == "model.metrics_attached")).one()
    assert row.subject == "text-a" and row.actor_id == "u_admin"
    assert row.detail["key"] == "benchmark" and len(row.detail["sha256"]) == 64
    assert "attached benchmark to text-a" in capsys.readouterr().out


def test_attach_refuses_other_keys(app, db, tmp_path, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    _version(db)
    f = tmp_path / "x.json"
    f.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["attach-metrics", "text-a", str(f), "--key", "overall"])


def test_attach_unknown_version(app, tmp_path, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    f = tmp_path / "x.json"
    f.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="not found"):
        main(["attach-metrics", "nope", str(f), "--key", "benchmark"])
```

- [x] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_models_active.py tests/test_cli.py -v`
Expected: FAIL — `/v1/models/active` is not a route (404 or 401), and `invalid choice: 'attach-metrics'`.

- [x] **Step 3: Implement**

Append to `apps/api/moderation_api/schemas/models.py`:

```python
class ActiveModelOut(BaseModel):
    detector: str
    model_version: str
    activated_at: str | None
    metrics: dict


class ActiveModelsOut(BaseModel):
    models: list[ActiveModelOut]
```

In `apps/api/moderation_api/routers/models.py`: change the FastAPI import to `from fastapi import APIRouter, Depends, Response`, add `ActiveModelOut, ActiveModelsOut` to the schemas import, and add **above** the existing `@router.get("", …)`:

```python
# DECISION: the public model card exposes only these metrics.json blocks; probes hold texts and
# artifact_uri / training_data_hash are internal (spec 02, Phase 7 note).
PUBLIC_METRIC_KEYS = (
    "version",
    "overall",
    "per_language",
    "per_dataset",
    "confusion",
    "latency_cpu_ms",
    "quantized",
    "robustness",
    "bias",
    "benchmark",
)
PUBLIC_BIAS_KEYS = ("templates", "jigsaw_bias")


def public_metrics(metrics: dict) -> dict:
    out = {k: metrics[k] for k in PUBLIC_METRIC_KEYS if k in metrics}
    if isinstance(out.get("bias"), dict):
        out["bias"] = {k: v for k, v in out["bias"].items() if k in PUBLIC_BIAS_KEYS}
    return out


@router.get("/active", response_model=ActiveModelsOut)
def active_models(response: Response, db: Session = Depends(get_db)) -> ActiveModelsOut:
    """Public model card data for the console /evaluation page (no authentication)."""
    rows = db.scalars(
        select(ModelVersion).where(ModelVersion.status == "active").order_by(ModelVersion.detector)
    )
    response.headers["Cache-Control"] = "public, max-age=60"
    return ActiveModelsOut(
        models=[
            ActiveModelOut(
                detector=mv.detector,
                model_version=mv.version,
                activated_at=_iso(mv.activated_at),
                metrics=public_metrics(mv.metrics or {}),
            )
            for mv in rows
        ]
    )
```

In `apps/api/moderation_api/cli.py`, add the imports (merge with what Phase 3 already imports; do not duplicate):

```python
import hashlib
import json
from pathlib import Path

from moderation_api.services.audit import write_audit
from moderation_api.services.governance import get_version
```

and the command:

```python
ATTACHABLE_KEYS = ("benchmark",)


def attach_metrics(args) -> None:
    raw = Path(args.file).read_bytes()
    data = json.loads(raw)
    with _session_factory()() as db:
        try:
            mv = get_version(db, args.version)
        except LookupError:
            raise SystemExit(f"model version {args.version} not found") from None
        # A new dict, so SQLAlchemy sees the JSON column change.
        mv.metrics = {**(mv.metrics or {}), args.key: data}
        write_audit(
            db,
            actor_id=args.actor,
            action="model.metrics_attached",
            subject=args.version,
            detail={"key": args.key, "sha256": hashlib.sha256(raw).hexdigest()},
        )
        db.commit()
    print(f"attached {args.key} to {args.version}")
```

In `main()`, before `args = p.parse_args(argv)`:

```python
    am = sub.add_parser("attach-metrics", help="store a JSON block in a version's metrics")
    am.add_argument("version")
    am.add_argument("file")
    # DECISION: only `benchmark` can be attached, so promotion-gate metrics cannot be edited here.
    am.add_argument("--key", choices=ATTACHABLE_KEYS, required=True)
    am.add_argument("--actor", default="cli")
    am.set_defaults(fn=attach_metrics)
```

In `docs/spec/02-api-contract.md`, after the Phase 3 `/v1/models` section (or after "Operational endpoints" if that section is elsewhere), add:

````markdown
<!-- added during Phase 7 -->
### GET /v1/models/active (public)

No authentication. Model card data for the console `/evaluation` page.

```json
{ "models": [ { "detector": "text", "model_version": "text-xlmr-…", "activated_at": "…", "metrics": { "…": "public metrics.json blocks" } } ] }
```

One entry per detector that has an `active` version, sorted by detector. `metrics` holds only `version, overall, per_language, per_dataset, confusion, latency_cpu_ms, quantized, robustness, bias.templates, bias.jigsaw_bias, benchmark`; probe texts and artifact locations are never exposed. `Cache-Control: public, max-age=60`. `benchmark` is attached with `python -m moderation_api.cli attach-metrics VERSION FILE --key benchmark` (audited).
````

In `docs/spec/09-review-governance.md`, next to the list of audit actions, add: `<!-- added during Phase 7 --> Also \`model.metrics_attached\` (the \`attach-metrics\` CLI; detail holds the key and the attached file's SHA-256).`

- [x] **Step 4: Run tests to verify they pass**

Run: `make test && make lint`
Expected: PASS; coverage ≥ 85 %.

- [x] **Step 5: Commit**

```bash
git add apps/api/moderation_api/schemas/models.py apps/api/moderation_api/routers/models.py apps/api/moderation_api/cli.py apps/api/tests/test_models_active.py apps/api/tests/test_cli.py docs/spec/02-api-contract.md docs/spec/09-review-governance.md
git commit -m "feat(api): public GET /v1/models/active and attach-metrics CLI"
```

### Task 7: Console `/evaluation` page

**Files:**
- Create: `apps/console/src/lib/evaluation.ts`, `apps/console/src/lib/evaluation.test.ts`, `apps/console/src/components/evaluation-tables.tsx`, `apps/console/src/app/evaluation/page.tsx`, `apps/console/e2e/evaluation.spec.ts`
- Modify: `apps/console/src/app/layout.tsx` (nav), `apps/console/src/app/page.tsx` (limitations link)

**Interfaces:**
- Consumes: `GET /v1/models/active` (Task 6); `apiFetch`, `ApiProblem` (`src/lib/api.ts`); shadcn `Table, TableHeader, TableBody, TableRow, TableHead, TableCell` from `src/components/ui/table.tsx` (check the export names in that file); benchmark JSON keys (Task 4); e2e seed active version `text-stub-0.0.1` (Phase 3).
- Produces: types `ModelMetrics`, `BenchmarkSystem`, `Benchmark`, `ActiveModel`, `ActiveModels`; `LABELS`, `LANGUAGES`, `SYSTEMS`, `SYSTEM_NAMES`; `fmt(x, digits=2)`, `pct(x)`, `languageRows(m)`, `confusionRows(m)`, `robustnessRows(m)`, `biasRows(m)`, `benchmarkRows(m)`; `ModelCard({ model })` with `data-testid` sections `per-language`, `confusion`, `robustness`, `bias`, `latency`, `benchmark`.

Read the client-component guide in `apps/console/node_modules/next/dist/docs/` before writing the page.

- [x] **Step 1: Write the failing unit test**

`apps/console/src/lib/evaluation.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import {
  benchmarkRows,
  biasRows,
  confusionRows,
  fmt,
  languageRows,
  pct,
  robustnessRows,
  type ModelMetrics,
} from "./evaluation";

// Fixture values for rendering only; not results.
const M: ModelMetrics = {
  overall: { macro_f1: 0.7, n: 10 },
  per_language: { "ur-Latn": { macro_f1: 0.55, n: 3 }, en: { macro_f1: 0.61, n: 4 }, xx: { macro_f1: 0.1, n: 1 } },
  confusion: [
    [3, 1, 0, 0],
    [0, 2, 0, 0],
    [0, 0, 1, 0],
    [1, 0, 0, 4],
  ],
  robustness: {
    attacks: {
      zero_width: { n: 4, drop_points: 2.5, label_kept: 0.9 },
      homoglyph: { n: 0 },
      leet: { n: 5, drop_points: 10, label_kept: 0.75 },
    },
    mean_drop_points: 6.25,
    max_drop_points: 10,
    max_drop_attack: "leet",
    passed: true,
  },
  bias: {
    templates: { fpr_overall: 0.02, per_group: { religion: { n: 40, fpr: 0.05 } }, max_group_fpr: 0.05, max_group: "religion", passed: true },
  },
  benchmark: {
    date: "2026-12-10",
    systems: {
      ours: {
        system: "ours",
        hardware: "laptop CPU",
        macro_f1: { overall: 0.7, en: 0.61, ur: 0.5, "ur-Latn": 0.55 },
        identity_fpr: 0.02,
        adversarial_mean_drop: 6.25,
        latency_ms: { median: 18.2, n: 100 },
        cost_per_1k_usd: null,
      },
    },
  },
};

describe("evaluation rows", () => {
  it("formats missing values as pending", () => {
    expect(fmt(undefined)).toBe("pending");
    expect(fmt(null)).toBe("pending");
    expect(fmt(0.6123)).toBe("0.61");
    expect(pct(0.05)).toBe("5.0%");
    expect(pct(undefined)).toBe("pending");
  });

  it("orders languages en, ur, ur-Latn, then others", () => {
    expect(languageRows(M).map((r) => r.language)).toEqual(["en", "ur-Latn", "xx"]);
    expect(languageRows(M)[0]).toEqual({ language: "en", macroF1: "0.61", n: 4 });
    expect(languageRows({})).toEqual([]);
  });

  it("labels confusion rows", () => {
    expect(confusionRows(M)[3]).toEqual({ label: "neutral", cells: [1, 0, 0, 4] });
  });

  it("keeps attacks that measured something, sorted", () => {
    expect(robustnessRows(M)).toEqual([
      { attack: "leet", n: 5, drop: "10.0", kept: "75.0%" },
      { attack: "zero_width", n: 4, drop: "2.5", kept: "90.0%" },
    ]);
  });

  it("lists bias per group", () => {
    expect(biasRows(M)).toEqual([{ group: "religion", n: 40, fpr: "5.0%" }]);
  });

  it("has a row for every system, pending when not run", () => {
    const rows = benchmarkRows(M);
    expect(rows.map((r) => r.key)).toEqual(["ours", "baseline", "detoxify", "llama_guard_3", "shieldgemma"]);
    expect(rows[0]).toMatchObject({ overall: "0.70", urLatn: "0.55", identityFpr: "2.0%", latency: "18", cost: "pending" });
    expect(rows[3]).toMatchObject({ system: "Llama Guard 3 8B", overall: "pending", hardware: "pending" });
  });
});
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/console && npx vitest run src/lib/evaluation.test.ts`
Expected: FAIL — `Failed to resolve import "./evaluation"`.

- [x] **Step 3: Implement the library**

`apps/console/src/lib/evaluation.ts`:

```ts
export const LABELS = ["hate", "offensive", "harassment", "neutral"] as const;
export const LANGUAGES = ["en", "ur", "ur-Latn"] as const;
export const SYSTEMS = ["ours", "baseline", "detoxify", "llama_guard_3", "shieldgemma"] as const;
export const SYSTEM_NAMES: Record<string, string> = {
  ours: "Ours (XLM-R, active version)",
  baseline: "Our baseline (TF-IDF + LR)",
  detoxify: "Detoxify (unbiased)",
  llama_guard_3: "Llama Guard 3 8B",
  shieldgemma: "ShieldGemma 2B",
};

type F1Block = { macro_f1: number; accuracy?: number; n?: number };
type Attack = { n: number; acc_original?: number; acc_perturbed?: number; drop_points?: number; label_kept?: number };

export type BenchmarkSystem = {
  system: string;
  version?: string;
  hardware?: string;
  macro_f1: Record<string, number>;
  identity_fpr: number | null;
  adversarial_mean_drop: number | null;
  latency_ms: { median: number | null; n: number };
  cost_per_1k_usd: number | null;
  label_mapping?: string;
};

export type Benchmark = { date: string; systems: Record<string, BenchmarkSystem>; missing?: string[]; caveat?: string };

export type ModelMetrics = {
  version?: string;
  overall?: F1Block;
  per_language?: Record<string, F1Block>;
  per_dataset?: Record<string, F1Block>;
  confusion?: number[][];
  latency_cpu_ms?: { p50: number; p95: number };
  quantized?: boolean;
  robustness?: {
    attacks: Record<string, Attack>;
    mean_drop_points: number;
    max_drop_points: number;
    max_drop_attack: string | null;
    passed: boolean;
  };
  bias?: {
    templates?: {
      fpr_overall: number;
      per_group: Record<string, { n: number; fpr: number }>;
      max_group_fpr: number;
      max_group: string;
      passed: boolean;
    };
  };
  benchmark?: Benchmark;
};

export type ActiveModel = { detector: string; model_version: string; activated_at: string | null; metrics: ModelMetrics };
export type ActiveModels = { models: ActiveModel[] };

export function fmt(x: number | null | undefined, digits = 2): string {
  return x === null || x === undefined || Number.isNaN(x) ? "pending" : x.toFixed(digits);
}

export function pct(x: number | null | undefined): string {
  return x === null || x === undefined ? "pending" : `${(x * 100).toFixed(1)}%`;
}

export function languageRows(m: ModelMetrics) {
  const per = m.per_language ?? {};
  const known: string[] = LANGUAGES.filter((l) => per[l]);
  const others = Object.keys(per)
    .filter((k) => !known.includes(k))
    .sort();
  return [...known, ...others].map((k) => ({ language: k, macroF1: fmt(per[k].macro_f1), n: per[k].n ?? null }));
}

export function confusionRows(m: ModelMetrics) {
  return (m.confusion ?? []).map((cells, i) => ({ label: LABELS[i] ?? `#${i}`, cells }));
}

export function robustnessRows(m: ModelMetrics) {
  return Object.entries(m.robustness?.attacks ?? {})
    .filter(([, a]) => a.n > 0)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([attack, a]) => ({ attack, n: a.n, drop: fmt(a.drop_points, 1), kept: pct(a.label_kept) }));
}

export function biasRows(m: ModelMetrics) {
  return Object.entries(m.bias?.templates?.per_group ?? {}).map(([group, g]) => ({ group, n: g.n, fpr: pct(g.fpr) }));
}

export function benchmarkRows(m: ModelMetrics) {
  const systems = m.benchmark?.systems ?? {};
  return SYSTEMS.map((key) => {
    const s = systems[key];
    return {
      key,
      system: SYSTEM_NAMES[key],
      overall: fmt(s?.macro_f1?.overall),
      en: fmt(s?.macro_f1?.en),
      ur: fmt(s?.macro_f1?.ur),
      urLatn: fmt(s?.macro_f1?.["ur-Latn"]),
      identityFpr: pct(s?.identity_fpr),
      advDrop: fmt(s?.adversarial_mean_drop, 1),
      latency: fmt(s?.latency_ms?.median, 0),
      cost: s?.cost_per_1k_usd == null ? "pending" : `$${s.cost_per_1k_usd.toFixed(4)}`,
      hardware: s?.hardware || "pending",
    };
  });
}
```

- [x] **Step 4: Run the unit test**

Run: `cd apps/console && npx vitest run src/lib/evaluation.test.ts`
Expected: PASS (6 tests).

- [x] **Step 5: Component, page, navigation, e2e test**

`apps/console/src/components/evaluation-tables.tsx`:

```tsx
import type { ReactNode } from "react";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import {
  LABELS,
  benchmarkRows,
  biasRows,
  confusionRows,
  fmt,
  languageRows,
  pct,
  robustnessRows,
  type ActiveModel,
} from "@/lib/evaluation";

function Section({ title, testId, children }: { title: string; testId: string; children: ReactNode }) {
  return (
    <section className="space-y-2" data-testid={testId}>
      <h3 className="text-base font-semibold">{title}</h3>
      {children}
    </section>
  );
}

function Pending({ what }: { what: string }) {
  return <p className="text-sm text-muted-foreground">Pending: {what} not in this version&apos;s metrics.</p>;
}

function Grid({ head, rows }: { head: string[]; rows: (string | number | null)[][] }) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          {head.map((h) => (
            <TableHead key={h}>{h}</TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((r, i) => (
          <TableRow key={i}>
            {r.map((c, j) => (
              <TableCell key={j}>{c ?? "unknown"}</TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

export function ModelCard({ model }: { model: ActiveModel }) {
  const m = model.metrics;
  const langs = languageRows(m);
  const conf = confusionRows(m);
  const t = m.bias?.templates;
  return (
    <article className="space-y-8">
      <h2 className="text-lg font-semibold">
        {model.detector} model <span className="font-mono">{model.model_version}</span>
      </h2>
      <Section title="Macro-F1 per language" testId="per-language">
        {langs.length ? (
          <Grid
            head={["language", "macro-F1", "n"]}
            rows={[["overall", fmt(m.overall?.macro_f1), m.overall?.n ?? null], ...langs.map((r) => [r.language, r.macroF1, r.n])]}
          />
        ) : (
          <Pending what="per-language metrics" />
        )}
      </Section>
      <Section title="Confusion matrix (rows true, columns predicted)" testId="confusion">
        {conf.length ? (
          <Grid head={["true \\ predicted", ...LABELS]} rows={conf.map((r) => [r.label, ...r.cells])} />
        ) : (
          <Pending what="confusion matrix" />
        )}
      </Section>
      <Section title="Robustness (adversarial suite)" testId="robustness">
        {m.robustness ? (
          <>
            <p className="text-sm">
              Mean drop {fmt(m.robustness.mean_drop_points, 1)} points; worst {m.robustness.max_drop_attack ?? "none"}{" "}
              {fmt(m.robustness.max_drop_points, 1)} points.
            </p>
            <Grid head={["attack", "n", "drop (points)", "label kept"]} rows={robustnessRows(m).map((r) => [r.attack, r.n, r.drop, r.kept])} />
          </>
        ) : (
          <Pending what="robustness suite" />
        )}
      </Section>
      <Section title="Bias: false positives on identity templates" testId="bias">
        {t ? (
          <>
            <p className="text-sm">
              Overall {pct(t.fpr_overall)}; highest group {t.max_group} {pct(t.max_group_fpr)}.
            </p>
            <Grid head={["group", "n", "FPR"]} rows={biasRows(m).map((r) => [r.group, r.n, r.fpr])} />
          </>
        ) : (
          <Pending what="bias suite" />
        )}
      </Section>
      <Section title="Latency" testId="latency">
        {m.latency_cpu_ms ? (
          <p className="text-sm">
            Single text on CPU: p50 {fmt(m.latency_cpu_ms.p50, 0)} ms, p95 {fmt(m.latency_cpu_ms.p95, 0)} ms.
          </p>
        ) : (
          <Pending what="latency" />
        )}
      </Section>
      <Section title="Benchmark against external moderators" testId="benchmark">
        <Grid
          head={["system", "macro-F1", "en", "ur", "ur-Latn", "identity FPR", "adv. drop", "median ms", "cost / 1k", "hardware"]}
          rows={benchmarkRows(m).map((r) => [r.system, r.overall, r.en, r.ur, r.urLatn, r.identityFpr, r.advDrop, r.latency, r.cost, r.hardware])}
        />
        {m.benchmark?.caveat && <p className="text-xs text-muted-foreground">{m.benchmark.caveat}</p>}
      </Section>
    </article>
  );
}
```

`apps/console/src/app/evaluation/page.tsx`:

```tsx
"use client";

import { useEffect, useState } from "react";
import { ModelCard } from "@/components/evaluation-tables";
import { ApiProblem, apiFetch } from "@/lib/api";
import type { ActiveModels } from "@/lib/evaluation";

export default function EvaluationPage() {
  const [data, setData] = useState<ActiveModels | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiFetch<ActiveModels>("/v1/models/active")
      .then(setData)
      .catch((e) => setError(e instanceof ApiProblem ? `${e.problem.title}: ${e.problem.detail}` : String(e)));
  }, []);

  return (
    <div className="space-y-8">
      <header className="space-y-2">
        <h1 className="text-xl font-semibold">Evaluation</h1>
        <p className="max-w-2xl text-sm text-muted-foreground">
          The public model card of the versions serving requests now. Every number comes from the evaluation scripts run on
          pinned test data; values not measured yet say pending. Decisions are advisory: keep a human in the loop.
        </p>
      </header>
      {error && <p role="alert">Could not load the model card: {error}</p>}
      {!data && !error && <p className="text-sm text-muted-foreground">Loading…</p>}
      {data && data.models.length === 0 && <p>No active model version is published yet.</p>}
      {data?.models.map((m) => <ModelCard key={m.detector} model={m} />)}
    </div>
  );
}
```

In `apps/console/src/app/layout.tsx` add `["/evaluation", "Evaluation"],` to `NAV` after `["/docs", "Docs"]` (leave Phase 3's role links as they are).

In `apps/console/src/app/page.tsx`, in the Limitations list, replace `<li>Per-language accuracy is published with each model version.</li>` with:

```tsx
          <li>
            Per-language accuracy, robustness, bias and a benchmark against other moderators are published on the{" "}
            <Link href="/evaluation" className="underline">
              Evaluation
            </Link>{" "}
            page.
          </li>
```

`apps/console/e2e/evaluation.spec.ts`:

```ts
import { expect, test } from "@playwright/test";

// Fixture values for rendering only; not results.
const FIXTURE = {
  models: [
    {
      detector: "text",
      model_version: "text-xlmr-fixture",
      activated_at: "2026-12-10T00:00:00Z",
      metrics: {
        overall: { macro_f1: 0.5, n: 10 },
        per_language: { en: { macro_f1: 0.61, n: 4 }, ur: { macro_f1: 0.42, n: 3 }, "ur-Latn": { macro_f1: 0.55, n: 3 } },
        confusion: [
          [1, 0, 0, 0],
          [0, 1, 0, 0],
          [0, 0, 1, 0],
          [0, 0, 0, 1],
        ],
        latency_cpu_ms: { p50: 20, p95: 40 },
        benchmark: {
          date: "2026-12-10",
          systems: {
            ours: {
              system: "ours",
              hardware: "laptop CPU",
              macro_f1: { overall: 0.5, en: 0.61, ur: 0.42, "ur-Latn": 0.55 },
              identity_fpr: 0.02,
              adversarial_mean_drop: 5,
              latency_ms: { median: 20, n: 10 },
              cost_per_1k_usd: null,
            },
          },
          caveat: "The LLM guards are zero-shot on our taxonomy.",
        },
      },
    },
  ],
};

test("evaluation page renders the active model card", async ({ page }) => {
  await page.route("**/v1/models/active", (route) => route.fulfill({ json: FIXTURE }));
  await page.goto("/evaluation");
  await expect(page.getByRole("heading", { name: /text-xlmr-fixture/ })).toBeVisible();
  await expect(page.getByTestId("per-language")).toContainText("0.61");
  await expect(page.getByTestId("robustness")).toContainText("Pending");
  await expect(page.getByTestId("benchmark")).toContainText("Llama Guard 3 8B");
  await expect(page.getByTestId("benchmark")).toContainText("laptop CPU");
  await expect(page.getByTestId("benchmark")).toContainText("zero-shot");
});

test("evaluation page reads the live API", async ({ page }) => {
  await page.goto("/evaluation");
  // active version seeded by e2e/seed_governance.py (Phase 3)
  await expect(page.getByText("text-stub-0.0.1")).toBeVisible();
});
```

- [x] **Step 6: Run all console checks**

Run: `cd apps/console && npm test && npm run typecheck && npx eslint src && E2E_PYTHON=../api/.venv/Scripts/python npx playwright test`
Expected: PASS, including both evaluation specs and every earlier spec.

- [x] **Step 7: Commit**

```bash
git add apps/console/src/lib/evaluation.ts apps/console/src/lib/evaluation.test.ts apps/console/src/components/evaluation-tables.tsx apps/console/src/app/evaluation/page.tsx apps/console/src/app/layout.tsx apps/console/src/app/page.tsx apps/console/e2e/evaluation.spec.ts
git commit -m "feat(console): public /evaluation page from GET /v1/models/active"
```

---


## Track C — Security in code and CI

### Task 8: Per-IP limit in front of auth

**Files:**
- Modify: `apps/api/moderation_api/ratelimit.py`, `apps/api/moderation_api/settings.py`, `apps/api/moderation_api/main.py`, `apps/api/.env.example`, `docs/spec/02-api-contract.md`, `docs/spec/13-privacy-security.md`
- Create: `apps/api/tests/test_ip_ratelimit.py`

**Interfaces:**
- Consumes: `TokenBucketLimiter.check(key_id, per_min) -> (allowed, remaining, retry_s)` (`ratelimit.py`); `problem(request, status, type_, detail)` (`errors.py`).
- Produces: `Settings.ip_rate_limit_per_min: int = 200` (env `IP_RATE_LIMIT_PER_MIN`; `0` disables); `IpRateLimitMiddleware` (applies to paths starting `/v1/`, skips `OPTIONS`); `app.state.ip_limiter: TokenBucketLimiter`. 429 body is problem+json `rate_limited` with `Retry-After`.

- [x] **Step 1: Write the failing test**

`apps/api/tests/test_ip_ratelimit.py`:

```python
from moderation_api.settings import Settings


def test_default_is_200_per_minute():
    assert Settings(_env_file=None).ip_rate_limit_per_min == 200


def test_ip_limit_applies_before_auth(client, settings):
    settings.ip_rate_limit_per_min = 2
    codes = [client.get("/v1/usage").status_code for _ in range(3)]
    assert codes == [401, 401, 429]
    r = client.get("/v1/usage")
    assert r.headers["content-type"].startswith("application/problem+json")
    assert r.json()["type"].endswith("/rate_limited")
    assert int(r.headers["retry-after"]) >= 1
    assert r.headers["x-request-id"].startswith("req_")


def test_ip_limit_counts_valid_keys_too(client, settings, auth):
    settings.ip_rate_limit_per_min = 1
    assert client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth).status_code == 200
    assert client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth).status_code == 429


def test_operational_endpoints_are_not_limited(client, settings):
    settings.ip_rate_limit_per_min = 1
    assert [client.get("/health").status_code for _ in range(3)] == [200, 200, 200]


def test_zero_disables(client, settings):
    settings.ip_rate_limit_per_min = 0
    assert {client.get("/v1/usage").status_code for _ in range(5)} == {401}
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_ip_ratelimit.py -v`
Expected: FAIL — `AttributeError`/validation error for `ip_rate_limit_per_min`, and `[401, 401, 401]` instead of a 429.

- [x] **Step 3: Implement**

In `apps/api/moderation_api/settings.py`, after `rate_limit_backend`:

```python
    # Global per-client-address limit on /v1/* in front of auth (spec 13); 0 disables.
    ip_rate_limit_per_min: int = 200
```

Append to `apps/api/moderation_api/ratelimit.py` (add `from starlette.middleware.base import BaseHTTPMiddleware` and `from moderation_api.errors import problem` to the imports):

```python
class IpRateLimitMiddleware(BaseHTTPMiddleware):
    """Per-client-address token bucket on /v1/*, checked before authentication (spec 13).

    DECISION: keyed on request.client.host and kept in process memory; behind a proxy that
    hides client addresses set IP_RATE_LIMIT_PER_MIN=0 (documented in docs/security-review.md).
    """

    async def dispatch(self, request, call_next):
        per_min = request.app.state.settings.ip_rate_limit_per_min
        if per_min > 0 and request.url.path.startswith("/v1/") and request.method != "OPTIONS":
            ip = request.client.host if request.client else "unknown"
            allowed, _, retry = request.app.state.ip_limiter.check(f"ip:{ip}", per_min)
            if not allowed:
                resp = problem(
                    request,
                    429,
                    "rate_limited",
                    f"{per_min} requests per minute allowed per client address",
                )
                resp.headers["Retry-After"] = str(retry)
                return resp
        return await call_next(request)
```

In `apps/api/moderation_api/main.py`: import `IpRateLimitMiddleware` with `TokenBucketLimiter`; in `create_app`, make the first middleware line

```python
    # Added first so RequestIdMiddleware and CORS wrap it: its 429s get X-Request-Id and CORS headers.
    app.add_middleware(IpRateLimitMiddleware)
    app.add_middleware(RequestIdMiddleware)
```

and next to `app.state.limiter = TokenBucketLimiter()` add `app.state.ip_limiter = TokenBucketLimiter()`.

In `apps/api/.env.example`, after `RATE_LIMIT_BACKEND`, add:

```
# Per-client-address limit on /v1/* before auth (0 disables). Raise it for k6 load tests from one machine.
IP_RATE_LIMIT_PER_MIN=200
```

In `docs/spec/02-api-contract.md`, Rate limiting section, add:

```markdown
- <!-- added during Phase 7 --> A global per-client-address limit (`IP_RATE_LIMIT_PER_MIN`, default 200) applies to every `/v1/*` request before authentication; exceeding it returns the same `429 rate_limited` problem with `Retry-After` (no `X-RateLimit-*` headers, which describe the key's bucket).
```

In `docs/spec/13-privacy-security.md`, after the rate-limiting bullet, add:

```markdown
<!-- added during Phase 7 --> Implemented as `IpRateLimitMiddleware` on `/v1/*` (setting `IP_RATE_LIMIT_PER_MIN`, `0` disables), keyed on the connection's client address and kept per process (with N replicas the effective limit is up to N × 200). Load tests from one machine must raise it. Behind a proxy that hides client addresses all callers share one bucket; the deployment check in the Phase 7 plan (Task 18.1) decides whether to keep it on.
```

- [x] **Step 4: Run tests to verify they pass**

Run: `make test && make lint`
Expected: PASS. If an existing test makes more than 200 `/v1/*` calls in one test, set `ip_rate_limit_per_min=0` in that test's settings rather than changing the default.

- [x] **Step 5: Commit**

```bash
git add apps/api/moderation_api/ratelimit.py apps/api/moderation_api/settings.py apps/api/moderation_api/main.py apps/api/.env.example apps/api/tests/test_ip_ratelimit.py docs/spec/02-api-contract.md docs/spec/13-privacy-security.md
git commit -m "feat(api): per-client-address rate limit in front of auth"
```

### Task 9: Security regression tests mapped to OWASP API Top 10

**Files:**
- Create: `apps/api/tests/test_security.py`

**Interfaces:**
- Consumes: fixtures `client`, `auth`, `api_key`, `db`, `settings` (`tests/conftest.py`); `generate_key`, `ApiKey`.
- Produces: tests named `test_api1_*`, `test_api2_*`, `test_api3_*`, `test_api8_*`, cited by `docs/security-review.md` (Task 15).

These tests pin behaviour the review relies on. Most should already pass; that is expected for a characterisation test. **Any test that fails is a security finding**: fix it in this task if the fix is small and local (one function), otherwise mark the test `@pytest.mark.xfail(reason="finding: <one line>", strict=True)` and record the finding as open in `docs/security-review.md` (Task 15).

- [x] **Step 1: Write the tests**

`apps/api/tests/test_security.py`:

```python
"""Security regression tests; names carry the OWASP API Security Top 10 (2023) item."""

import logging
import re

import jwt

from moderation_api.auth import generate_key
from moderation_api.db.models import ApiKey


def _second_key(db) -> dict:
    key, prefix, h = generate_key("test")
    db.add(
        ApiKey(
            id="key_other",
            user_id="u_test",
            name="other",
            environment="test",
            prefix=prefix,
            key_hash=h,
        )
    )
    db.commit()
    return {"Authorization": f"Bearer {key}"}


def _jwt(settings, sub="u_jwt") -> dict:
    settings.supabase_jwt_secret = "test-secret"
    tok = jwt.encode(
        {"sub": sub, "email": f"{sub}@example.com", "aud": "authenticated"},
        "test-secret",
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {tok}"}


def test_api1_feedback_on_another_keys_request_is_404(client, auth, db):
    rid = client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth).json()[
        "request_id"
    ]
    r = client.post(
        "/v1/feedback",
        json={"request_id": rid, "correct_label": "hate"},
        headers=_second_key(db),
    )
    assert r.status_code == 404


def test_api2_right_prefix_wrong_secret_is_401_even_when_cached(client, auth, api_key):
    assert client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth).status_code == 200
    forged = api_key[:-1] + ("A" if api_key[-1] != "A" else "B")
    r = client.post(
        "/v1/moderate/text", json={"text": "hi"}, headers={"Authorization": f"Bearer {forged}"}
    )
    assert r.status_code == 401


def test_api2_console_jwt_is_not_an_api_key(client, settings):
    r = client.post("/v1/moderate/text", json={"text": "hi"}, headers=_jwt(settings))
    assert r.status_code == 401


def test_api2_unsigned_jwt_is_rejected(client, settings):
    settings.supabase_jwt_secret = "test-secret"
    tok = jwt.encode({"sub": "u_jwt", "aud": "authenticated"}, "", algorithm="none")
    assert client.get("/v1/keys", headers={"Authorization": f"Bearer {tok}"}).status_code == 401


def test_api3_key_responses_never_carry_hashes(client, settings):
    h = _jwt(settings)
    created = client.post("/v1/keys", json={"name": "k"}, headers=h).json()
    listed = client.get("/v1/keys", headers=h).json()
    for body in (created, *listed):
        assert "key_hash" not in body and "user_id" not in body
    assert all("key" not in k for k in listed)


def test_api8_cors_refuses_other_origins(client):
    r = client.options(
        "/v1/moderate/text",
        headers={"Origin": "https://not-the-console.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in r.headers


def test_api8_raw_text_is_not_logged_at_info(client, auth, caplog):
    caplog.set_level(logging.INFO)
    client.post("/v1/moderate/text", json={"text": "unique marker zq81x"}, headers=auth)
    assert "zq81x" not in caplog.text


def test_api8_openapi_contains_no_real_keys(client):
    assert not re.search(r"mk_(live|test)_[A-Za-z0-9]{32}", client.get("/openapi.json").text)
```

- [x] **Step 2: Run the tests**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_security.py -v`
Expected: PASS for all 8. For any FAIL, follow the rule above (fix small and local, or `xfail(strict=True)` + open finding), then re-run until the file is green.

- [x] **Step 3: Full suite and lint**

Run: `make test && make lint`
Expected: PASS.

- [x] **Step 4: Commit**

```bash
git add apps/api/tests/test_security.py
git commit -m "test(api): security regression tests mapped to OWASP API Top 10"
```

(If Step 2 needed a fix, add the fixed source file and use `fix(api): <finding>` as a separate commit before this one.)

### Task 10: Lock file, weekly dependency audits, triage document

**Files:**
- Create: `apps/api/scripts/lock.sh`, `apps/api/requirements.lock` (generated), `apps/api/tests/test_requirements_lock.py`, `.github/workflows/security.yml`, `.github/security/pip-audit-ignore.txt`, `docs/security/dependency-audit.md`
- Modify: `docs/spec/13-privacy-security.md` (note)

**Interfaces:**
- Produces: `apps/api/requirements.lock` (every direct dependency of `apps/api/pyproject.toml` pinned `==`); workflow `security` (weekly, manual, and on PRs touching lock files); `docs/security/dependency-audit.md` triage table read by Task 15.

- [x] **Step 1: Write the failing test**

`apps/api/tests/test_requirements_lock.py`:

```python
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _name(req: str) -> str:
    return re.split(r"[<>=!~\[; ]", req, maxsplit=1)[0].lower().replace("_", "-")


def test_lock_pins_every_direct_dependency():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "dependencies"
    ]
    lock = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    pinned = {
        m.group(1).lower().replace("_", "-")
        for m in re.finditer(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?==", lock, re.M)
    }
    missing = sorted({_name(d) for d in deps} - pinned)
    assert not missing, f"requirements.lock is stale; run apps/api/scripts/lock.sh ({missing})"
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_requirements_lock.py -v`
Expected: FAIL with `FileNotFoundError: … requirements.lock`.

- [x] **Step 3: Generate the lock**

`apps/api/scripts/lock.sh`:

```sh
#!/usr/bin/env sh
# Regenerate apps/api/requirements.lock for Linux / Python 3.12 (the deploy target) by running
# pip-compile inside python:3.12-slim, so a Windows or macOS host still gets the Linux set
# (uvicorn[standard] pulls uvloop only on Linux).
set -eu
cd "$(dirname "$0")/.."
HOST_DIR=$(pwd -W 2>/dev/null || pwd)
MSYS_NO_PATHCONV=1 docker run --rm -v "$HOST_DIR:/src" -w /src python:3.12-slim sh -c \
  "pip install -q pip-tools && pip-compile -q --strip-extras --no-emit-index-url -o requirements.lock pyproject.toml"
```

Run: `sh apps/api/scripts/lock.sh` (needs Docker and network).
If Docker is not available, run instead `cd apps/api && .venv/Scripts/pip install pip-tools && .venv/Scripts/pip-compile -q --strip-extras --no-emit-index-url -o requirements.lock pyproject.toml`, then add this first line to the lock: `# generated on Windows; Linux-only packages (uvloop) are missing; regenerate with scripts/lock.sh`, and list "regenerate the lock on Linux" under owner follow-ups in `docs/security/dependency-audit.md`. If neither has network, stop this task and report it blocked (the remaining tasks do not depend on it).

- [x] **Step 4: Run the test**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_requirements_lock.py -v`
Expected: PASS.

- [x] **Step 5: Weekly audit workflow**

`.github/security/pip-audit-ignore.txt`:

```
# One vulnerability id per line (e.g. a PYSEC- or GHSA- id), each with a triage row in
# docs/security/dependency-audit.md. Lines starting with # are ignored.
```

`.github/workflows/security.yml`:

```yaml
name: security
on:
  schedule:
    - cron: "0 3 * * 1" # Mondays 03:00 UTC
  workflow_dispatch:
  pull_request:
    paths:
      - apps/api/requirements.lock
      - apps/api/pyproject.toml
      - apps/console/package-lock.json
      - apps/extension/package-lock.json
      - .github/security/**
jobs:
  pip-audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install pip-audit
      - name: audit the API lock file
        run: |
          ignores=$(grep -v '^[[:space:]]*#' .github/security/pip-audit-ignore.txt | awk 'NF {print "--ignore-vuln " $1}')
          pip-audit -r apps/api/requirements.lock $ignores
  npm-audit:
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        dir: [apps/console, apps/extension]
    defaults: { run: { working-directory: "${{ matrix.dir }}" } }
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with: { node-version: "24" }
      - run: npm audit --omit=dev --audit-level=high
```

(`apps/extension` exists after Task 11; if this task runs first, the matrix entry fails until then — run Task 11 before triggering the workflow.)

- [x] **Step 6: Run the audits locally and write the triage document** (needs network)

Run, from the repo root:

```bash
apps/api/.venv/Scripts/pip install pip-audit
apps/api/.venv/Scripts/pip-audit -r apps/api/requirements.lock -f json -o "$TEMP/pip-audit.json" ; echo "exit $?"
(cd apps/console && npm audit --omit=dev --json > "$TEMP/npm-audit-console.json") ; echo "exit $?"
```

Create `docs/security/dependency-audit.md` and fill it **only** from those outputs (copy package, installed version, advisory id, fix version; never guess severities). With no network, keep the table with one row `pending | first CI run of .github/workflows/security.yml`.

```markdown
# Dependency audit and triage

Weekly `pip-audit` (API lock file) and `npm audit --omit=dev --audit-level=high` (console, extension) run in `.github/workflows/security.yml`. Every finding gets a row here. Decisions: **upgrade** (bump and regenerate the lock), **ignore** (add the id to `.github/security/pip-audit-ignore.txt` with the reason here), **not reachable** (the vulnerable code path is not used; say why).

Scope: `apps/api` is deployed; `apps/console` is deployed; `apps/extension` has no runtime dependencies; `ml/` is offline training tooling, never deployed, and is not audited in CI.

| date | component | package | installed | advisory | fixed in | decision | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YYYY-MM-DD | apps/api | … | … | … | … | … | open / done |

## Owner follow-ups

- (filled when a decision needs the owner, e.g. accepting a risk with no fix available)
```

For each finding with a fix available in a compatible version: bump the lower bound in `pyproject.toml` or run `npm install <pkg>@<fixed>` in the console, regenerate the lock, run `make test` / console checks, and mark the row `upgrade` / `done`. Findings without a compatible fix stay `open` and are listed under Owner follow-ups.

- [x] **Step 7: Spec note**

In `docs/spec/13-privacy-security.md`, after the dependencies bullet, add:

```markdown
<!-- added during Phase 7 --> `apps/api/requirements.lock` is generated by `apps/api/scripts/lock.sh` (pip-compile in `python:3.12-slim`) and audited weekly; the Docker image still installs from `pyproject.toml` until the owner switches the build to the lock (deliberate deploy change). Triage lives in `docs/security/dependency-audit.md`.
```

- [x] **Step 8: Run checks and commit**

Run: `make test && make lint`
Expected: PASS.

```bash
git add apps/api/scripts/lock.sh apps/api/requirements.lock apps/api/tests/test_requirements_lock.py .github/workflows/security.yml .github/security/pip-audit-ignore.txt docs/security/dependency-audit.md docs/spec/13-privacy-security.md
git commit -m "ci: weekly pip-audit and npm audit with a pinned API lock file"
```

(Commit any dependency upgrades from Step 6 separately as `fix(deps): …`.)

---

## Track D — Chrome extension (`apps/extension/`)

### Task 11: Extension scaffold, manifest, settings, policy, offsets, batcher

**Files:**
- Create: `apps/extension/package.json`, `apps/extension/package-lock.json` (by npm), `apps/extension/tsconfig.json`, `apps/extension/vitest.config.ts`, `apps/extension/build.mjs`, `apps/extension/manifest.json`, `apps/extension/src/manifest.test.ts`, `apps/extension/src/lib/types.ts`, `apps/extension/src/lib/settings.ts`, `apps/extension/src/lib/settings.test.ts`, `apps/extension/src/lib/policy.ts`, `apps/extension/src/lib/policy.test.ts`, `apps/extension/src/lib/offsets.ts`, `apps/extension/src/lib/offsets.test.ts`, `apps/extension/src/lib/batcher.ts`, `apps/extension/src/lib/batcher.test.ts`

**Interfaces:**
- Produces (`types.ts`): `Lang = "en" | "ur" | "ur-Latn"`; `LANGS: Lang[]`; `Sensitivity = "flag" | "limit" | "remove"`; `Settings = { apiBase, apiKey, sensitivity, languages: Lang[] }`; `Span = { start, end, text, weight }`; `Decision = { label, severity, recommended_action, confidence }`; `Explanation = { method, spans }`; `TextResult = { request_id, model_version, language_detected, decision, explanation }`; `ThreadMessageIn = { id, author_id, text, reply_to: string | null }`; `ThreadResult = { request_id, model_version, messages: { id, language_detected, decision, explanation }[] }`; `Verdict = { blur, label, severity, action, requestId, spans, explainable }`; `ModerateItem = { id, text }`; `Msg` (`moderate` | `moderate_thread` | `explain`); `ModerateReply = { verdicts: Record<string, Verdict>; error?: string }`; `ExplainReply = { explanation: Explanation | null; error?: string }`.
- Produces: `DEFAULTS: Settings`; `validateSettings(raw: Partial<Settings>) -> { ok: true; settings } | { ok: false; errors: string[] }`; `originPattern(apiBase) -> string`; `ACTION_RANK`; `shouldBlur(action, languageDetected, settings) -> boolean`; `cpToUtf16(text, cp) -> number`; `segments(text, spans) -> { text; weight: number | null }[]`; `class Batcher<T>(flush, max = 20, waitMs = 500)` with `add(item)`, `flushNow()`.

- [x] **Step 1: Scaffold the package**

`apps/extension/package.json`:

```json
{
  "name": "moderation-extension",
  "version": "0.1.0",
  "private": true,
  "type": "module",
  "description": "Showcase Chrome extension for the moderation API (demo client, not part of the API SLA)",
  "scripts": {
    "build": "node build.mjs",
    "test": "vitest run",
    "typecheck": "tsc --noEmit"
  }
}
```

Run: `cd apps/extension && npm install -D typescript esbuild vitest jsdom @types/chrome @types/node` (needs network; npm writes `package-lock.json` with the current versions — do not hand-edit versions).

`apps/extension/tsconfig.json`:

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "lib": ["ES2022", "DOM", "DOM.Iterable"],
    "types": ["chrome", "node"],
    "strict": true,
    "noEmit": true,
    "skipLibCheck": true,
    "isolatedModules": true
  },
  "include": ["src"]
}
```

`apps/extension/vitest.config.ts`:

```ts
import { defineConfig } from "vitest/config";

export default defineConfig({ test: { include: ["src/**/*.test.ts"], environment: "node" } });
```

`apps/extension/build.mjs`:

```js
import { build } from "esbuild";
import { cpSync, mkdirSync, rmSync } from "node:fs";

rmSync("dist", { recursive: true, force: true });
mkdirSync("dist");
await build({
  entryPoints: { background: "src/background.ts", content: "src/content.ts", options: "src/options.ts" },
  bundle: true,
  format: "iife",
  target: "chrome120",
  outdir: "dist",
  logLevel: "info",
});
for (const [from, to] of [
  ["manifest.json", "manifest.json"],
  ["static/options.html", "options.html"],
  ["static/content.css", "content.css"],
]) {
  cpSync(from, `dist/${to}`);
}
```

(`dist/` is already ignored by the root `.gitignore`.)

- [x] **Step 2: Write the failing tests**

`apps/extension/src/manifest.test.ts`:

```ts
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const m = JSON.parse(readFileSync(new URL("../manifest.json", import.meta.url), "utf8"));

describe("manifest", () => {
  it("is MV3 with the least permissions", () => {
    expect(m.manifest_version).toBe(3);
    expect(m.permissions).toEqual(["storage"]);
    expect(m.host_permissions).toBeUndefined();
    expect(m.optional_host_permissions).toEqual(["https://*/*", "http://localhost/*", "http://127.0.0.1/*"]);
  });

  it("runs on YouTube and calls the API from the service worker", () => {
    expect(m.content_scripts).toEqual([
      { matches: ["https://www.youtube.com/*"], js: ["content.js"], css: ["content.css"], run_at: "document_idle" },
    ]);
    expect(m.background).toEqual({ service_worker: "background.js" });
    expect(m.options_page).toBe("options.html");
    expect(m.description).toMatch(/demo/i);
  });
});
```

`apps/extension/src/lib/settings.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { originPattern, validateSettings } from "./settings";

const KEY = "mk_test_" + "a".repeat(32);

describe("validateSettings", () => {
  it("accepts a complete https configuration and trims the trailing slash", () => {
    const r = validateSettings({ apiBase: "https://api.example.org/", apiKey: KEY, sensitivity: "limit", languages: ["en", "ur"] });
    expect(r).toEqual({ ok: true, settings: { apiBase: "https://api.example.org", apiKey: KEY, sensitivity: "limit", languages: ["en", "ur"] } });
  });

  it("allows http only for localhost", () => {
    expect(validateSettings({ apiBase: "http://localhost:8000", apiKey: KEY, sensitivity: "flag", languages: ["en"] }).ok).toBe(true);
    expect(validateSettings({ apiBase: "http://api.example.org", apiKey: KEY, sensitivity: "flag", languages: ["en"] }).ok).toBe(false);
  });

  it("lists every problem", () => {
    const r = validateSettings({ apiBase: "nope", apiKey: "sk-123", sensitivity: undefined, languages: [] });
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.errors).toHaveLength(4);
  });
});

describe("originPattern", () => {
  it("drops the port so Chrome matches any port on that host", () => {
    expect(originPattern("http://localhost:8000")).toBe("http://localhost/*");
    expect(originPattern("https://api.example.org/base")).toBe("https://api.example.org/*");
  });
});
```

`apps/extension/src/lib/policy.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { shouldBlur } from "./policy";
import type { Settings } from "./types";

const s = (sensitivity: Settings["sensitivity"], languages: Settings["languages"] = ["en", "ur", "ur-Latn"]): Settings => ({
  apiBase: "https://api.example.org",
  apiKey: "k",
  sensitivity,
  languages,
});

describe("shouldBlur", () => {
  it("ranks actions allow < flag < limit < remove = escalate", () => {
    expect(shouldBlur("allow", "en", s("flag"))).toBe(false);
    expect(shouldBlur("flag", "en", s("flag"))).toBe(true);
    expect(shouldBlur("flag", "en", s("limit"))).toBe(false);
    expect(shouldBlur("limit", "en", s("limit"))).toBe(true);
    expect(shouldBlur("limit", "en", s("remove"))).toBe(false);
    expect(shouldBlur("escalate", "en", s("remove"))).toBe(true);
  });

  it("treats an unknown action as flag", () => {
    expect(shouldBlur("quarantine", "en", s("flag"))).toBe(true);
    expect(shouldBlur("quarantine", "en", s("limit"))).toBe(false);
  });

  it("only blurs chosen languages", () => {
    expect(shouldBlur("remove", "ur", s("flag", ["en"]))).toBe(false);
  });
});
```

`apps/extension/src/lib/offsets.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { cpToUtf16, segments } from "./offsets";

describe("offsets", () => {
  it("converts code point offsets to UTF-16 indices", () => {
    expect(cpToUtf16("abc", 2)).toBe(2);
    expect(cpToUtf16("😀 bad", 2)).toBe(3);
    expect(cpToUtf16("x", 9)).toBe(1);
  });

  it("splits text into weighted segments", () => {
    expect(segments("😀 bad day", [{ start: 2, end: 5, text: "bad", weight: 0.8 }])).toEqual([
      { text: "😀 ", weight: null },
      { text: "bad", weight: 0.8 },
      { text: " day", weight: null },
    ]);
  });

  it("keeps the larger weight where spans overlap", () => {
    expect(
      segments("abcd", [
        { start: 0, end: 3, text: "abc", weight: 0.2 },
        { start: 1, end: 2, text: "b", weight: 0.9 },
      ]),
    ).toEqual([
      { text: "a", weight: 0.2 },
      { text: "b", weight: 0.9 },
      { text: "c", weight: 0.2 },
      { text: "d", weight: null },
    ]);
  });
});
```

`apps/extension/src/lib/batcher.test.ts`:

```ts
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Batcher } from "./batcher";

describe("Batcher", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("flushes 500 ms after the last item", () => {
    const out: string[][] = [];
    const b = new Batcher<string>((items) => void out.push(items));
    b.add("a");
    vi.advanceTimersByTime(400);
    b.add("b");
    vi.advanceTimersByTime(400);
    expect(out).toEqual([]);
    vi.advanceTimersByTime(100);
    expect(out).toEqual([["a", "b"]]);
  });

  it("flushes at once at 20 items", () => {
    const out: number[][] = [];
    const b = new Batcher<number>((items) => void out.push(items));
    for (let i = 0; i < 21; i++) b.add(i);
    expect(out).toHaveLength(1);
    expect(out[0]).toHaveLength(20);
    vi.advanceTimersByTime(500);
    expect(out[1]).toEqual([20]);
  });
});
```

- [x] **Step 3: Run tests to verify they fail**

Run: `cd apps/extension && npx vitest run`
Expected: FAIL — `ENOENT … manifest.json` and `Failed to resolve import "./settings"` (and the other modules).

- [x] **Step 4: Implement**

`apps/extension/manifest.json`:

```json
{
  "manifest_version": 3,
  "name": "Moderation API demo for YouTube",
  "version": "0.1.0",
  "description": "Demo client for the moderation API: blurs YouTube comments the API flags. Not part of the API SLA.",
  "permissions": ["storage"],
  "optional_host_permissions": ["https://*/*", "http://localhost/*", "http://127.0.0.1/*"],
  "background": { "service_worker": "background.js" },
  "content_scripts": [
    { "matches": ["https://www.youtube.com/*"], "js": ["content.js"], "css": ["content.css"], "run_at": "document_idle" }
  ],
  "options_page": "options.html"
}
```

`apps/extension/src/lib/types.ts`:

```ts
export type Lang = "en" | "ur" | "ur-Latn";
export const LANGS: Lang[] = ["en", "ur", "ur-Latn"];
export type Sensitivity = "flag" | "limit" | "remove";
export type Settings = { apiBase: string; apiKey: string; sensitivity: Sensitivity; languages: Lang[] };

export type Span = { start: number; end: number; text: string; weight: number };
export type Decision = { label: string; severity: string; recommended_action: string; confidence: number };
export type Explanation = { method: string; spans: Span[] };
export type TextResult = {
  request_id: string;
  model_version: string;
  language_detected: string;
  decision: Decision;
  explanation: Explanation;
};
export type ThreadMessageIn = { id: string; author_id: string; text: string; reply_to: string | null };
export type ThreadResult = {
  request_id: string;
  model_version: string;
  messages: { id: string; language_detected: string; decision: Decision; explanation: Explanation }[];
};

export type Verdict = {
  blur: boolean;
  label: string;
  severity: string;
  action: string;
  requestId: string;
  spans: Span[];
  explainable: boolean;
};
export type ModerateItem = { id: string; text: string };
export type Msg =
  | { type: "moderate"; items: ModerateItem[] }
  | { type: "moderate_thread"; messages: ThreadMessageIn[] }
  | { type: "explain"; requestId: string };
export type ModerateReply = { verdicts: Record<string, Verdict>; error?: string };
export type ExplainReply = { explanation: Explanation | null; error?: string };
```

`apps/extension/src/lib/settings.ts`:

```ts
import { LANGS, type Lang, type Sensitivity, type Settings } from "./types";

export const DEFAULTS: Settings = { apiBase: "", apiKey: "", sensitivity: "flag", languages: [...LANGS] };
const KEY = /^mk_(live|test)_[A-Za-z0-9]{32}$/;
const SENSITIVITIES: Sensitivity[] = ["flag", "limit", "remove"];

export function validateSettings(
  raw: Partial<Settings>,
): { ok: true; settings: Settings } | { ok: false; errors: string[] } {
  const errors: string[] = [];
  let apiBase = "";
  try {
    const u = new URL((raw.apiBase ?? "").trim());
    const local = u.hostname === "localhost" || u.hostname === "127.0.0.1";
    // DECISION: https only, except a local API during development.
    if (!(u.protocol === "https:" || (local && u.protocol === "http:"))) {
      errors.push("API URL must use https (http is allowed only for localhost).");
    }
    apiBase = u.origin + u.pathname.replace(/\/+$/, "");
  } catch {
    errors.push("API URL is not a valid URL.");
  }
  if (!KEY.test(raw.apiKey ?? "")) {
    errors.push("API key must look like mk_live_… or mk_test_… with 32 characters after the prefix.");
  }
  if (!SENSITIVITIES.includes(raw.sensitivity as Sensitivity)) errors.push("Choose a sensitivity.");
  const languages = (raw.languages ?? []).filter((l): l is Lang => LANGS.includes(l as Lang));
  if (!languages.length) errors.push("Choose at least one language.");
  if (errors.length) return { ok: false, errors };
  return { ok: true, settings: { apiBase, apiKey: raw.apiKey!, sensitivity: raw.sensitivity as Sensitivity, languages } };
}

/** Chrome host-permission pattern for the API; no port, so it matches any port on the host. */
export function originPattern(apiBase: string): string {
  const u = new URL(apiBase);
  return `${u.protocol}//${u.hostname}/*`;
}
```

`apps/extension/src/lib/policy.ts`:

```ts
import type { Settings } from "./types";

// DECISION: escalate ranks with remove; an unknown action ranks as flag.
export const ACTION_RANK: Record<string, number> = { allow: 0, flag: 1, limit: 2, remove: 3, escalate: 3 };
const THRESHOLD: Record<Settings["sensitivity"], number> = { flag: 1, limit: 2, remove: 3 };

export function shouldBlur(action: string, languageDetected: string, s: Settings): boolean {
  const rank = ACTION_RANK[action] ?? 1;
  return rank >= THRESHOLD[s.sensitivity] && (s.languages as string[]).includes(languageDetected);
}
```

`apps/extension/src/lib/offsets.ts`:

```ts
import type { Span } from "./types";

/** API spans are Unicode code point offsets (spec 02); JavaScript strings index UTF-16 units. */
export function cpToUtf16(text: string, cp: number): number {
  let i = 0;
  for (let n = 0; n < cp && i < text.length; n++) {
    i += text.codePointAt(i)! > 0xffff ? 2 : 1;
  }
  return i;
}

export function segments(text: string, spans: Span[]): { text: string; weight: number | null }[] {
  const w: (number | null)[] = new Array(text.length).fill(null);
  for (const s of spans) {
    const a = cpToUtf16(text, s.start);
    const b = cpToUtf16(text, s.end);
    for (let i = a; i < b; i++) w[i] = Math.max(w[i] ?? 0, s.weight);
  }
  const out: { text: string; weight: number | null }[] = [];
  for (let i = 0; i < text.length; i++) {
    const last = out[out.length - 1];
    if (last && last.weight === w[i]) last.text += text[i];
    else out.push({ text: text[i], weight: w[i] });
  }
  return out;
}
```

`apps/extension/src/lib/batcher.ts`:

```ts
/** Collects items and flushes them 500 ms after the last one, or at once at 20 (spec 10). */
export class Batcher<T> {
  private queue: T[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    private readonly flush: (items: T[]) => void | Promise<void>,
    private readonly max = 20,
    private readonly waitMs = 500,
  ) {}

  add(item: T): void {
    this.queue.push(item);
    if (this.queue.length >= this.max) {
      this.flushNow();
      return;
    }
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = setTimeout(() => this.flushNow(), this.waitMs);
  }

  flushNow(): void {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    if (!this.queue.length) return;
    const items = this.queue;
    this.queue = [];
    void this.flush(items);
  }
}
```

- [x] **Step 5: Run tests and typecheck**

Run: `cd apps/extension && npx vitest run && npx tsc --noEmit`
Expected: PASS (14 tests); typecheck clean. (`npm run build` needs the entry points from Tasks 12–13 and is first run in Task 13.)

- [x] **Step 6: Commit**

```bash
git add apps/extension/package.json apps/extension/package-lock.json apps/extension/tsconfig.json apps/extension/vitest.config.ts apps/extension/build.mjs apps/extension/manifest.json apps/extension/src
git commit -m "feat(extension): MV3 scaffold with settings, policy, offsets and batcher"
```

### Task 12: API client and service worker message handler

**Files:**
- Create: `apps/extension/src/lib/api.ts`, `apps/extension/src/lib/api.test.ts`, `apps/extension/src/lib/handler.ts`, `apps/extension/src/lib/handler.test.ts`, `apps/extension/src/background.ts`

**Interfaces:**
- Consumes: Task 11 types, `validateSettings`, `shouldBlur`, `DEFAULTS`.
- Produces: `class ApiError(status, type, retryAfterS: number | null, detail)`; `moderateText(s, text, f = fetch)`, `moderateThread(s, messages, f = fetch)`, `getExplanation(s, requestId, f = fetch)`; `withRetry(fn, sleep, attempts = 3)`; `mapLimit(items, limit, fn)`; `Deps = { settings: () => Promise<Partial<Settings>>; fetch: typeof fetch; sleep: (ms: number) => Promise<void> }`; `toVerdict(r, s, fromText: boolean) -> Verdict`; `handle(msg: Msg, deps: Deps) -> Promise<ModerateReply | ExplainReply>`; `EXPLAIN_POLL_MS = 700`, `EXPLAIN_POLLS = 10`.

- [x] **Step 1: Write the failing tests**

`apps/extension/src/lib/api.test.ts`:

```ts
import { describe, expect, it, vi } from "vitest";
import { ApiError, mapLimit, moderateText, withRetry } from "./api";
import type { Settings } from "./types";

const S: Settings = { apiBase: "https://api.example.org", apiKey: "mk_test_" + "a".repeat(32), sensitivity: "flag", languages: ["en"] };

describe("api client", () => {
  it("posts text with the key and returns the body", async () => {
    const f = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify({ request_id: "req_1" }), { status: 200 }));
    const r = await moderateText(S, "hello", f as unknown as typeof fetch);
    expect(r.request_id).toBe("req_1");
    const [url, init] = f.mock.calls[0];
    expect(url).toBe("https://api.example.org/v1/moderate/text");
    expect((init!.headers as Record<string, string>).Authorization).toBe(`Bearer ${S.apiKey}`);
    expect(JSON.parse(init!.body as string)).toEqual({ text: "hello", language: "auto", context: { platform: "youtube" } });
  });

  it("turns problem+json into ApiError with Retry-After", async () => {
    const body = { type: "https://docs.example/errors/rate_limited", detail: "60 per minute" };
    const f = async () => new Response(JSON.stringify(body), { status: 429, headers: { "retry-after": "3" } });
    await expect(moderateText(S, "x", f as unknown as typeof fetch)).rejects.toMatchObject({ status: 429, type: "rate_limited", retryAfterS: 3 });
  });
});

describe("withRetry", () => {
  it("waits Retry-After seconds on 429 and tries again", async () => {
    const sleep = vi.fn(async (_ms: number) => {});
    let n = 0;
    const r = await withRetry(async () => {
      if (n++ === 0) throw new ApiError(429, "rate_limited", 2, "slow down");
      return "ok";
    }, sleep);
    expect(r).toBe("ok");
    expect(sleep).toHaveBeenCalledWith(2000);
  });

  it("gives up after 3 attempts and does not retry other errors", async () => {
    const sleep = vi.fn(async (_ms: number) => {});
    await expect(withRetry(() => Promise.reject(new ApiError(429, "rate_limited", null, "")), sleep)).rejects.toBeInstanceOf(ApiError);
    expect(sleep).toHaveBeenCalledTimes(2);
    await expect(withRetry(() => Promise.reject(new ApiError(401, "unauthorized", null, "")), sleep)).rejects.toMatchObject({ status: 401 });
    expect(sleep).toHaveBeenCalledTimes(2);
  });
});

describe("mapLimit", () => {
  it("keeps order and limits concurrency", async () => {
    let running = 0;
    let peak = 0;
    const out = await mapLimit([1, 2, 3, 4, 5], 2, async (x) => {
      running++;
      peak = Math.max(peak, running);
      await new Promise((r) => setTimeout(r, 1));
      running--;
      return x * 10;
    });
    expect(out).toEqual([10, 20, 30, 40, 50]);
    expect(peak).toBe(2);
  });
});
```

`apps/extension/src/lib/handler.test.ts`:

```ts
import { describe, expect, it, vi } from "vitest";
import { handle, type Deps } from "./handler";
import type { ExplainReply, ModerateReply, Settings } from "./types";

const S: Settings = { apiBase: "https://api.example.org", apiKey: "mk_test_" + "a".repeat(32), sensitivity: "flag", languages: ["en", "ur-Latn"] };

const json = (body: unknown, status = 200, headers: Record<string, string> = {}) => new Response(JSON.stringify(body), { status, headers });

function textResult(id: string, action: string, lang = "en", method = "pending") {
  return {
    request_id: id,
    model_version: "text-stub-0.0.1",
    language_detected: lang,
    decision: { label: action === "allow" ? "neutral" : "hate", severity: "high", recommended_action: action, confidence: 0.9 },
    explanation: { method, spans: [] },
  };
}

function deps(route: (url: string, init?: RequestInit) => Response, settings: Partial<Settings> = S) {
  const calls: string[] = [];
  const d: Deps = {
    settings: async () => settings,
    sleep: vi.fn(async (_ms: number) => {}),
    fetch: (async (url: string, init?: RequestInit) => {
      calls.push(`${init?.method ?? "GET"} ${url}`);
      return route(url, init);
    }) as unknown as typeof fetch,
  };
  return { d, calls };
}

const bodyText = (init?: RequestInit) => JSON.parse(init!.body as string).text as string;

describe("handle", () => {
  it("moderates each item and decides blur", async () => {
    const { d } = deps((_u, init) => json(textResult(`req_${bodyText(init)}`, bodyText(init) === "bad" ? "remove" : "allow")));
    const r = (await handle({ type: "moderate", items: [{ id: "c1", text: "bad" }, { id: "c2", text: "fine" }] }, d)) as ModerateReply;
    expect(r.verdicts.c1).toMatchObject({ blur: true, label: "hate", action: "remove", requestId: "req_bad", explainable: true });
    expect(r.verdicts.c2.blur).toBe(false);
    expect(r.error).toBeUndefined();
  });

  it("does not blur a language the user did not choose", async () => {
    const { d } = deps(() => json(textResult("req_1", "remove", "ur")));
    const r = (await handle({ type: "moderate", items: [{ id: "c1", text: "x" }] }, d)) as ModerateReply;
    expect(r.verdicts.c1.blur).toBe(false);
  });

  it("reports missing settings without calling the API", async () => {
    const { d, calls } = deps(() => json({}), { apiBase: "", apiKey: "" });
    const r = (await handle({ type: "moderate", items: [{ id: "c1", text: "x" }] }, d)) as ModerateReply;
    expect(r).toEqual({ verdicts: {}, error: "Open the extension options and set the API URL and key." });
    expect(calls).toEqual([]);
  });

  it("reports failed items and keeps the others", async () => {
    const { d } = deps((_u, init) =>
      bodyText(init) === "boom" ? json({ type: "x/internal_error", detail: "" }, 500) : json(textResult("req_ok", "flag")),
    );
    const r = (await handle({ type: "moderate", items: [{ id: "a", text: "boom" }, { id: "b", text: "ok" }] }, d)) as ModerateReply;
    expect(Object.keys(r.verdicts)).toEqual(["b"]);
    expect(r.error).toContain("500");
  });

  it("uses the thread endpoint and falls back to single texts when it is unavailable", async () => {
    const thread = {
      type: "moderate_thread" as const,
      messages: [
        { id: "m1", author_id: "a1", text: "top", reply_to: null },
        { id: "m2", author_id: "a2", text: "bad", reply_to: "m1" },
      ],
    };
    const ok = deps(() =>
      json({
        request_id: "req_t",
        model_version: "thread-v1",
        messages: thread.messages.map((m) => ({
          id: m.id,
          language_detected: "en",
          decision: textResult("", m.text === "bad" ? "limit" : "allow").decision,
          explanation: { method: "occlusion", spans: [] },
        })),
      }),
    );
    const r1 = (await handle(thread, ok.d)) as ModerateReply;
    expect(ok.calls).toEqual(["POST https://api.example.org/v1/moderate/thread"]);
    expect(r1.verdicts.m2).toMatchObject({ blur: true, requestId: "req_t", explainable: false });

    const down = deps((url, init) =>
      url.endsWith("/thread")
        ? json({ type: "x/detector_unavailable", detail: "" }, 503)
        : json(textResult("req_s", bodyText(init) === "bad" ? "limit" : "allow")),
    );
    const r2 = (await handle(thread, down.d)) as ModerateReply;
    expect(down.calls.filter((c) => c.endsWith("/v1/moderate/text"))).toHaveLength(2);
    expect(r2.verdicts.m2.blur).toBe(true);
  });

  it("polls the explanation until it is ready", async () => {
    let n = 0;
    const { d, calls } = deps(() =>
      n++ === 0
        ? json({ request_id: "req_1", model_version: "v", status: "pending", explanation: { method: "pending", spans: [] } })
        : json({ request_id: "req_1", model_version: "v", status: "ready", explanation: { method: "occlusion", spans: [{ start: 0, end: 3, text: "bad", weight: 0.7 }] } }),
    );
    const r = (await handle({ type: "explain", requestId: "req_1" }, d)) as ExplainReply;
    expect(r.explanation?.spans[0].text).toBe("bad");
    expect(calls).toEqual(["GET https://api.example.org/v1/requests/req_1/explanation", "GET https://api.example.org/v1/requests/req_1/explanation"]);
    expect(d.sleep).toHaveBeenCalledWith(700);
  });
});
```

- [x] **Step 2: Run tests to verify they fail**

Run: `cd apps/extension && npx vitest run src/lib/api.test.ts src/lib/handler.test.ts`
Expected: FAIL — `Failed to resolve import "./api"` / `"./handler"`.

- [x] **Step 3: Implement**

`apps/extension/src/lib/api.ts`:

```ts
import type { Explanation, Settings, TextResult, ThreadMessageIn, ThreadResult } from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    public type: string,
    public retryAfterS: number | null,
    detail: string,
  ) {
    super(`${status} ${type}${detail ? `: ${detail}` : ""}`);
  }
}

async function call<T>(s: Settings, path: string, init: RequestInit, f: typeof fetch): Promise<T> {
  const res = await f(`${s.apiBase}${path}`, {
    ...init,
    headers: { Authorization: `Bearer ${s.apiKey}`, "content-type": "application/json" },
  });
  if (!res.ok) {
    let type = "unknown";
    let detail = res.statusText;
    try {
      const p = await res.json();
      type = String(p.type ?? "").split("/").pop() || type;
      detail = p.detail ?? detail;
    } catch {
      // body is not problem+json
    }
    const ra = res.headers.get("retry-after");
    throw new ApiError(res.status, type, ra ? Number(ra) : null, detail);
  }
  return (await res.json()) as T;
}

const CONTEXT = { platform: "youtube" };

export function moderateText(s: Settings, text: string, f: typeof fetch = fetch): Promise<TextResult> {
  return call(s, "/v1/moderate/text", { method: "POST", body: JSON.stringify({ text, language: "auto", context: CONTEXT }) }, f);
}

export function moderateThread(s: Settings, messages: ThreadMessageIn[], f: typeof fetch = fetch): Promise<ThreadResult> {
  return call(s, "/v1/moderate/thread", { method: "POST", body: JSON.stringify({ messages, language: "auto", context: CONTEXT }) }, f);
}

export function getExplanation(
  s: Settings,
  requestId: string,
  f: typeof fetch = fetch,
): Promise<{ status: string; explanation: Explanation }> {
  return call(s, `/v1/requests/${encodeURIComponent(requestId)}/explanation`, { method: "GET" }, f);
}

export async function withRetry<T>(fn: () => Promise<T>, sleep: (ms: number) => Promise<void>, attempts = 3): Promise<T> {
  for (let i = 1; ; i++) {
    try {
      return await fn();
    } catch (e) {
      if (!(e instanceof ApiError) || e.status !== 429 || i >= attempts) throw e;
      await sleep((e.retryAfterS ?? 1) * 1000);
    }
  }
}

export async function mapLimit<T, R>(items: T[], limit: number, fn: (item: T) => Promise<R>): Promise<R[]> {
  const out: R[] = new Array(items.length);
  let next = 0;
  async function worker() {
    while (next < items.length) {
      const i = next++;
      out[i] = await fn(items[i]);
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return out;
}
```

`apps/extension/src/lib/handler.ts`:

```ts
import { ApiError, getExplanation, mapLimit, moderateText, moderateThread, withRetry } from "./api";
import { shouldBlur } from "./policy";
import { validateSettings } from "./settings";
import type { Decision, Explanation, ExplainReply, ModerateItem, ModerateReply, Msg, Settings, Verdict } from "./types";

export type Deps = {
  settings: () => Promise<Partial<Settings>>;
  fetch: typeof fetch;
  sleep: (ms: number) => Promise<void>;
};

export const EXPLAIN_POLL_MS = 700;
export const EXPLAIN_POLLS = 10;
const CONCURRENCY = 2;
const NOT_CONFIGURED = "Open the extension options and set the API URL and key.";

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function toVerdict(
  r: { request_id: string; language_detected: string; decision: Decision; explanation: Explanation },
  s: Settings,
  fromText: boolean,
): Verdict {
  return {
    blur: shouldBlur(r.decision.recommended_action, r.language_detected, s),
    label: r.decision.label,
    severity: r.decision.severity,
    action: r.decision.recommended_action,
    requestId: r.request_id,
    spans: r.explanation.spans ?? [],
    // Only text requests have a per-request explanation endpoint to poll.
    explainable: fromText && r.explanation.method === "pending",
  };
}

async function moderateItems(items: ModerateItem[], s: Settings, d: Deps): Promise<ModerateReply> {
  // DECISION: the API has no batch endpoint; a batch is sent as single calls, two at a time.
  const results = await mapLimit(items, CONCURRENCY, async (it) => {
    try {
      const r = await withRetry(() => moderateText(s, it.text, d.fetch), d.sleep);
      return { id: it.id, verdict: toVerdict(r, s, true) as Verdict | null, error: null as string | null };
    } catch (e) {
      return { id: it.id, verdict: null, error: message(e) };
    }
  });
  const reply: ModerateReply = { verdicts: {} };
  for (const r of results) if (r.verdict) reply.verdicts[r.id] = r.verdict;
  const failed = results.find((r) => r.error);
  if (failed?.error) reply.error = failed.error;
  return reply;
}

async function explain(requestId: string, s: Settings, d: Deps): Promise<ExplainReply> {
  for (let i = 0; i < EXPLAIN_POLLS; i++) {
    try {
      const r = await getExplanation(s, requestId, d.fetch);
      if (r.status === "ready") return { explanation: r.explanation };
      if (r.status === "failed") return { explanation: null, error: "The API could not compute an explanation." };
    } catch (e) {
      return { explanation: null, error: message(e) };
    }
    await d.sleep(EXPLAIN_POLL_MS);
  }
  return { explanation: null, error: "The explanation is still being computed; try again." };
}

export async function handle(msg: Msg, d: Deps): Promise<ModerateReply | ExplainReply> {
  const v = validateSettings(await d.settings());
  if (!v.ok) return msg.type === "explain" ? { explanation: null, error: NOT_CONFIGURED } : { verdicts: {}, error: NOT_CONFIGURED };
  const s = v.settings;
  if (msg.type === "moderate") return moderateItems(msg.items, s, d);
  if (msg.type === "explain") return explain(msg.requestId, s, d);
  try {
    const r = await withRetry(() => moderateThread(s, msg.messages, d.fetch), d.sleep);
    const reply: ModerateReply = { verdicts: {} };
    for (const m of r.messages) reply.verdicts[m.id] = toVerdict({ ...m, request_id: r.request_id }, s, false);
    return reply;
  } catch (e) {
    // Thread detection is optional (Phase 4); without it, moderate each message on its own.
    if (e instanceof ApiError && (e.status === 404 || e.status === 503)) {
      return moderateItems(msg.messages.map((m) => ({ id: m.id, text: m.text })), s, d);
    }
    return { verdicts: {}, error: message(e) };
  }
}
```

`apps/extension/src/background.ts`:

```ts
import { handle, type Deps } from "./lib/handler";
import { DEFAULTS } from "./lib/settings";
import type { Msg, Settings } from "./lib/types";

const deps: Deps = {
  settings: async () => ({ ...DEFAULTS, ...((await chrome.storage.local.get(null)) as Partial<Settings>) }),
  fetch: globalThis.fetch.bind(globalThis),
  sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
};

// The service worker is the only place that calls the API (host permission requested in the
// options page); comment text is held in memory only for the duration of a request.
chrome.runtime.onMessage.addListener((msg: Msg, sender, sendResponse) => {
  if (sender.id !== chrome.runtime.id) return false;
  handle(msg, deps).then(sendResponse);
  return true; // keep the channel open for the async reply
});
```

- [x] **Step 4: Run tests and typecheck**

Run: `cd apps/extension && npx vitest run && npx tsc --noEmit`
Expected: PASS (25 tests); typecheck clean.

- [x] **Step 5: Commit**

```bash
git add apps/extension/src/lib/api.ts apps/extension/src/lib/api.test.ts apps/extension/src/lib/handler.ts apps/extension/src/lib/handler.test.ts apps/extension/src/background.ts
git commit -m "feat(extension): API client with 429 retry and service worker handler"
```

### Task 13: Content script, overlay and options page

**Files:**
- Create: `apps/extension/src/lib/youtube.ts`, `apps/extension/src/lib/youtube.test.ts`, `apps/extension/src/lib/youtube-thread.test.ts`, `apps/extension/src/lib/overlay.ts`, `apps/extension/src/lib/overlay.test.ts`, `apps/extension/src/lib/options-form.ts`, `apps/extension/src/lib/options-form.test.ts`, `apps/extension/src/content.ts`, `apps/extension/src/options.ts`, `apps/extension/static/options.html`, `apps/extension/static/content.css`

**Interfaces:**
- Consumes: Tasks 11–12 (`Batcher`, `segments`, `validateSettings`, `originPattern`, `DEFAULTS`, types).
- Produces: `SELECTORS`; `CommentRef = { id, textEl: HTMLElement, text, author, threadId, isReply }`; `collectNew(root: ParentNode) -> CommentRef[]`; `planRequests(batch, topOf, minReplies = 3) -> { singles: CommentRef[]; threads: CommentRef[][] }`; `authorId(name) -> Promise<string>`; `toThreadMessages(group) -> Promise<ThreadMessageIn[]>`; `applyVerdict(c, v, explain: (requestId) => Promise<ExplainReply>)`; `renderSpans(panel, text, spans)`; `readForm(form) -> Partial<Settings>`; `fillForm(form, s)`.

All knowledge of YouTube's page structure is in `SELECTORS`. The tests use hand-written HTML with those element names; whether the live page still uses them is checked by the owner in Task 18.7.

- [x] **Step 1: Write the failing tests**

`apps/extension/src/lib/youtube.test.ts`:

```ts
// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import { collectNew, planRequests, type CommentRef } from "./youtube";

const COMMENT = (author: string, text: string) =>
  `<ytd-comment-view-model><a id="author-text">${author}</a><span id="content-text">${text}</span></ytd-comment-view-model>`;

beforeEach(() => {
  document.body.innerHTML = `
    <ytd-comment-thread-renderer>
      ${COMMENT("@alice", "first comment")}
      <ytd-comment-replies-renderer>${COMMENT("@bob", "reply one")}${COMMENT("@carol", "  ")}</ytd-comment-replies-renderer>
    </ytd-comment-thread-renderer>`;
});

describe("collectNew", () => {
  it("finds comments once, skips empty ones and marks replies", () => {
    const refs = collectNew(document);
    expect(refs.map((r) => [r.text, r.author, r.isReply])).toEqual([
      ["first comment", "@alice", false],
      ["reply one", "@bob", true],
    ]);
    expect(refs[0].threadId).toBe(refs[1].threadId);
    expect(collectNew(document)).toEqual([]);
  });
});

function ref(id: string, threadId: string, isReply: boolean): CommentRef {
  return { id, textEl: document.createElement("span"), text: id, author: `@${id}`, threadId, isReply };
}

describe("planRequests", () => {
  it("sends a top comment with 3+ new replies as one thread, the rest singly", () => {
    const top1 = ref("t1", "T1", false);
    const batch = [top1, ref("r1", "T1", true), ref("r2", "T1", true), ref("r3", "T1", true), ref("r4", "T2", true), ref("t3", "T3", false)];
    const tops = new Map([["T1", top1]]);
    const plan = planRequests(batch, (t) => tops.get(t));
    expect(plan.threads.map((g) => g.map((c) => c.id))).toEqual([["t1", "r1", "r2", "r3"]]);
    expect(plan.singles.map((c) => c.id)).toEqual(["r4", "t3"]);
  });
});
```

`apps/extension/src/lib/youtube-thread.test.ts` (Node environment, which has `crypto.subtle`; jsdom may not):

```ts
import { describe, expect, it } from "vitest";
import { authorId, toThreadMessages, type CommentRef } from "./youtube";

function ref(id: string, threadId: string, isReply: boolean): CommentRef {
  return { id, textEl: {} as HTMLElement, text: id, author: `@${id}`, threadId, isReply };
}

describe("thread messages", () => {
  it("hashes authors and replies to the top comment", async () => {
    const msgs = await toThreadMessages([ref("t1", "T1", false), ref("r1", "T1", true)]);
    expect(msgs[0]).toMatchObject({ id: "t1", text: "t1", reply_to: null });
    expect(msgs[1]).toMatchObject({ id: "r1", reply_to: "t1" });
    expect(msgs[0].author_id).toMatch(/^[0-9a-f]{16}$/);
    expect(msgs[0].author_id).toBe(await authorId("@t1"));
    expect(msgs[0].author_id).not.toBe(msgs[1].author_id);
  });
});
```

`apps/extension/src/lib/overlay.test.ts`:

```ts
// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import { applyVerdict, renderSpans } from "./overlay";
import type { ExplainReply, Verdict } from "./types";
import type { CommentRef } from "./youtube";

function comment(text: string): CommentRef {
  document.body.innerHTML = `<div><span id="content-text"></span></div>`;
  const textEl = document.getElementById("content-text")!;
  textEl.textContent = text;
  return { id: "c1", textEl, text, author: "@a", threadId: "T1", isReply: false };
}

const V: Verdict = { blur: true, label: "hate", severity: "high", action: "remove", requestId: "req_1", spans: [], explainable: true };
const buttonNamed = (name: string) =>
  Array.from(document.querySelectorAll<HTMLButtonElement>(".mod-bar button")).find((b) => b.textContent === name)!;

describe("applyVerdict", () => {
  it("does nothing when the verdict does not blur", () => {
    const c = comment("hello");
    applyVerdict(c, { ...V, blur: false }, vi.fn());
    expect(c.textEl.classList.contains("mod-blur")).toBe(false);
    expect(document.querySelector(".mod-bar")).toBeNull();
  });

  it("blurs, labels and can be shown anyway", () => {
    const c = comment("you are bad");
    applyVerdict(c, V, vi.fn());
    expect(c.textEl.classList.contains("mod-blur")).toBe(true);
    expect(document.querySelector(".mod-bar")!.textContent).toContain("hate · high");
    buttonNamed("Show anyway").click();
    expect(c.textEl.classList.contains("mod-blur")).toBe(false);
  });

  it("Why? fetches pending spans and highlights them", async () => {
    const c = comment("you are bad");
    const explain = vi.fn(
      async (_id: string): Promise<ExplainReply> => ({ explanation: { method: "occlusion", spans: [{ start: 8, end: 11, text: "bad", weight: 0.7 }] } }),
    );
    applyVerdict(c, V, explain);
    buttonNamed("Why?").click();
    await vi.waitFor(() => expect(document.querySelector(".mod-why mark")?.textContent).toBe("bad"));
    expect(explain).toHaveBeenCalledWith("req_1");
  });
});

describe("renderSpans", () => {
  it("never interprets comment text as HTML", () => {
    const panel = document.createElement("div");
    renderSpans(panel, "<img src=x onerror=alert(1)> bad", [{ start: 29, end: 32, text: "bad", weight: 0.5 }]);
    expect(panel.querySelector("img")).toBeNull();
    expect(panel.textContent).toContain("<img src=x onerror=alert(1)>");
    expect(panel.querySelector("mark")?.textContent).toBe("bad");
  });

  it("says so when there are no spans", () => {
    const panel = document.createElement("div");
    renderSpans(panel, "x", []);
    expect(panel.textContent).toBe("No word-level explanation for this comment.");
  });
});
```

`apps/extension/src/lib/options-form.test.ts`:

```ts
// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { fillForm, readForm } from "./options-form";

describe("options form", () => {
  it("round-trips settings", () => {
    document.body.innerHTML = `<form>
      <input name="apiBase"><input name="apiKey">
      <select name="sensitivity"><option value="flag">flag</option><option value="limit">limit</option><option value="remove">remove</option></select>
      <input type="checkbox" name="languages" value="en"><input type="checkbox" name="languages" value="ur"><input type="checkbox" name="languages" value="ur-Latn">
    </form>`;
    const form = document.querySelector("form")!;
    fillForm(form, { apiBase: "https://api.example.org", apiKey: "mk_test_x", sensitivity: "limit", languages: ["en", "ur-Latn"] });
    expect(readForm(form)).toEqual({ apiBase: "https://api.example.org", apiKey: "mk_test_x", sensitivity: "limit", languages: ["en", "ur-Latn"] });
  });
});
```

- [x] **Step 2: Run tests to verify they fail**

Run: `cd apps/extension && npx vitest run src/lib/youtube.test.ts src/lib/youtube-thread.test.ts src/lib/overlay.test.ts src/lib/options-form.test.ts`
Expected: FAIL — unresolved imports `./youtube`, `./overlay`, `./options-form`.

- [x] **Step 3: Implement**

`apps/extension/src/lib/youtube.ts`:

```ts
import type { ThreadMessageIn } from "./types";

// Every assumption about YouTube's page structure lives here (checked in the live demo).
export const SELECTORS = {
  thread: "ytd-comment-thread-renderer",
  comment: "ytd-comment-view-model, ytd-comment-renderer",
  text: "#content-text",
  author: "#author-text",
  replies: "ytd-comment-replies-renderer",
};
const MAX_CHARS = 10000;

export type CommentRef = { id: string; textEl: HTMLElement; text: string; author: string; threadId: string; isReply: boolean };

let counter = 0;

/** Comments not seen before; marks their text element so each is returned once. */
export function collectNew(root: ParentNode): CommentRef[] {
  const out: CommentRef[] = [];
  for (const el of Array.from(root.querySelectorAll(SELECTORS.comment))) {
    const textEl = el.querySelector<HTMLElement>(SELECTORS.text);
    if (!textEl || textEl.dataset.modId) continue;
    const text = (textEl.textContent ?? "").trim().slice(0, MAX_CHARS);
    const thread = el.closest<HTMLElement>(SELECTORS.thread);
    if (!text || !thread) continue;
    if (!thread.dataset.modThread) thread.dataset.modThread = `t${++counter}`;
    const id = `c${++counter}`;
    textEl.dataset.modId = id;
    out.push({
      id,
      textEl,
      text,
      author: el.querySelector(SELECTORS.author)?.textContent?.trim() ?? "",
      threadId: thread.dataset.modThread!,
      isReply: el.closest(SELECTORS.replies) !== null,
    });
  }
  return out;
}

/** Reply chains with >= minReplies new replies go to /v1/moderate/thread (spec 10). */
export function planRequests(
  batch: CommentRef[],
  topOf: (threadId: string) => CommentRef | undefined,
  minReplies = 3,
): { singles: CommentRef[]; threads: CommentRef[][] } {
  const replies = new Map<string, CommentRef[]>();
  for (const c of batch) if (c.isReply) replies.set(c.threadId, [...(replies.get(c.threadId) ?? []), c]);
  const chains = [...replies].filter(([, rs]) => rs.length >= minReplies).map(([t]) => t);
  const threads = chains.map((t) => {
    const top = topOf(t);
    return top ? [top, ...replies.get(t)!] : replies.get(t)!;
  });
  return { singles: batch.filter((c) => !chains.includes(c.threadId)), threads };
}

/** Opaque author id: first 16 hex characters of SHA-256 of the visible handle. */
export async function authorId(name: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(name));
  return Array.from(new Uint8Array(digest).slice(0, 8), (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function toThreadMessages(group: CommentRef[]): Promise<ThreadMessageIn[]> {
  const top = group[0].isReply ? null : group[0];
  return Promise.all(
    group.map(async (c) => ({
      id: c.id,
      author_id: await authorId(c.author || "unknown"),
      text: c.text,
      reply_to: top === null || c === top ? null : top.id,
    })),
  );
}
```

`apps/extension/src/lib/overlay.ts`:

```ts
import { segments } from "./offsets";
import type { ExplainReply, Span, Verdict } from "./types";
import type { CommentRef } from "./youtube";

function button(label: string): HTMLButtonElement {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = label;
  return b;
}

/** Highlight spans with DOM nodes only; comment text is never parsed as HTML. */
export function renderSpans(panel: HTMLElement, text: string, spans: Span[]): void {
  panel.replaceChildren();
  if (!spans.length) {
    panel.textContent = "No word-level explanation for this comment.";
    return;
  }
  for (const seg of segments(text, spans)) {
    if (seg.weight === null) {
      panel.append(document.createTextNode(seg.text));
    } else {
      const mark = document.createElement("mark");
      mark.textContent = seg.text;
      mark.title = `weight ${seg.weight.toFixed(2)}`;
      panel.append(mark);
    }
  }
}

export function applyVerdict(c: CommentRef, v: Verdict, explain: (requestId: string) => Promise<ExplainReply>): void {
  if (!v.blur) return;
  c.textEl.classList.add("mod-blur");
  const bar = document.createElement("div");
  bar.className = "mod-bar";
  const label = document.createElement("span");
  label.textContent = `${v.label} · ${v.severity}`;
  const why = button("Why?");
  const show = button("Show anyway");
  show.addEventListener("click", () => {
    c.textEl.classList.remove("mod-blur");
    show.remove();
  });
  why.addEventListener("click", async () => {
    why.disabled = true;
    const panel = document.createElement("div");
    panel.className = "mod-why";
    bar.append(panel);
    if (v.spans.length || !v.explainable) {
      renderSpans(panel, c.text, v.spans);
      return;
    }
    panel.textContent = "Finding the words behind this decision…";
    const r = await explain(v.requestId);
    if (r.explanation) renderSpans(panel, c.text, r.explanation.spans);
    else panel.textContent = r.error ?? "No explanation available.";
  });
  bar.append(label, why, show);
  c.textEl.insertAdjacentElement("afterend", bar);
}
```

`apps/extension/src/lib/options-form.ts`:

```ts
import type { Lang, Sensitivity, Settings } from "./types";

export function readForm(form: HTMLFormElement): Partial<Settings> {
  const fd = new FormData(form);
  return {
    apiBase: String(fd.get("apiBase") ?? "").trim(),
    apiKey: String(fd.get("apiKey") ?? "").trim(),
    sensitivity: String(fd.get("sensitivity") ?? "") as Sensitivity,
    languages: fd.getAll("languages").map(String) as Lang[],
  };
}

export function fillForm(form: HTMLFormElement, s: Partial<Settings>): void {
  (form.elements.namedItem("apiBase") as HTMLInputElement).value = s.apiBase ?? "";
  (form.elements.namedItem("apiKey") as HTMLInputElement).value = s.apiKey ?? "";
  (form.elements.namedItem("sensitivity") as HTMLSelectElement).value = s.sensitivity ?? "flag";
  for (const box of Array.from(form.querySelectorAll<HTMLInputElement>('input[name="languages"]'))) {
    box.checked = (s.languages ?? []).includes(box.value as Lang);
  }
}
```

`apps/extension/src/content.ts`:

```ts
import { Batcher } from "./lib/batcher";
import { applyVerdict } from "./lib/overlay";
import type { ExplainReply, ModerateReply, Msg } from "./lib/types";
import { collectNew, planRequests, toThreadMessages, type CommentRef } from "./lib/youtube";

function send<T>(msg: Msg): Promise<T> {
  return chrome.runtime.sendMessage(msg) as Promise<T>;
}

const explain = (requestId: string) => send<ExplainReply>({ type: "explain", requestId });
const tops = new Map<string, CommentRef>();
let warned = false;

function show(refs: CommentRef[], reply: ModerateReply): void {
  if (reply.error && !warned) {
    warned = true;
    console.warn(`[moderation demo] ${reply.error}`);
  }
  for (const c of refs) {
    const v = reply.verdicts[c.id];
    if (v) applyVerdict(c, v, explain);
  }
}

const batcher = new Batcher<CommentRef>(async (batch) => {
  const plan = planRequests(batch, (t) => tops.get(t));
  if (plan.singles.length) {
    show(plan.singles, await send<ModerateReply>({ type: "moderate", items: plan.singles.map((c) => ({ id: c.id, text: c.text })) }));
  }
  for (const group of plan.threads) {
    show(group, await send<ModerateReply>({ type: "moderate_thread", messages: await toThreadMessages(group) }));
  }
});

function scan(): void {
  // DECISION: YouTube navigates without page loads, so the script runs on every page and acts on /watch.
  if (location.pathname !== "/watch") return;
  for (const c of collectNew(document)) {
    if (!c.isReply) tops.set(c.threadId, c);
    batcher.add(c);
  }
}

new MutationObserver(scan).observe(document.body, { childList: true, subtree: true });
scan();
```

`apps/extension/src/options.ts`:

```ts
import { fillForm, readForm } from "./lib/options-form";
import { DEFAULTS, originPattern, validateSettings } from "./lib/settings";
import type { Settings } from "./lib/types";

const form = document.querySelector<HTMLFormElement>("#options")!;
const status = document.querySelector<HTMLElement>("#status")!;

chrome.storage.local.get(null).then((stored) => fillForm(form, { ...DEFAULTS, ...(stored as Partial<Settings>) }));

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const v = validateSettings(readForm(form));
  if (!v.ok) {
    status.textContent = v.errors.join(" ");
    return;
  }
  const granted = await chrome.permissions.request({ origins: [originPattern(v.settings.apiBase)] });
  if (!granted) {
    status.textContent = "The extension needs permission to reach the API URL to work.";
    return;
  }
  await chrome.storage.local.set(v.settings);
  status.textContent = "Saved. Reload the YouTube tab.";
});
```

`apps/extension/static/options.html`:

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>Moderation API demo — options</title>
    <style>
      body { font: 14px/1.5 system-ui, sans-serif; max-width: 36rem; margin: 2rem auto; color: #111; }
      label { display: block; margin-top: 1rem; font-weight: 600; }
      input[type="url"], input[type="password"], select { width: 100%; padding: 0.4rem; }
      fieldset { margin-top: 1rem; }
      #status { margin-top: 1rem; }
    </style>
  </head>
  <body>
    <h1>Moderation API demo</h1>
    <p>
      A demo client for the moderation API, not part of the API SLA. Visible YouTube comments are sent to the API you
      configure; the extension does not store comment text. Your key is kept in this browser's extension storage.
    </p>
    <form id="options">
      <label for="apiBase">API URL</label>
      <input id="apiBase" name="apiBase" type="url" required placeholder="https://…" />
      <label for="apiKey">API key</label>
      <input id="apiKey" name="apiKey" type="password" required autocomplete="off" />
      <label for="sensitivity">Blur comments when the recommended action is</label>
      <select id="sensitivity" name="sensitivity">
        <option value="flag">flag and above</option>
        <option value="limit">limit and above</option>
        <option value="remove">remove only</option>
      </select>
      <fieldset>
        <legend>Languages to moderate</legend>
        <label><input type="checkbox" name="languages" value="en" /> English</label>
        <label><input type="checkbox" name="languages" value="ur" /> Urdu</label>
        <label><input type="checkbox" name="languages" value="ur-Latn" /> Roman Urdu</label>
      </fieldset>
      <p><button type="submit">Save</button></p>
    </form>
    <p id="status" role="status"></p>
    <script src="options.js"></script>
  </body>
</html>
```

`apps/extension/static/content.css`:

```css
.mod-blur { filter: blur(6px); user-select: none; }
.mod-bar {
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 4px 0; padding: 4px 8px;
  font: 12px/1.4 Roboto, Arial, sans-serif; color: #0f0f0f; background: #fff; border-radius: 8px;
}
.mod-bar button {
  cursor: pointer; border: 1px solid #606060; border-radius: 12px; background: #fff; color: #0f0f0f; padding: 2px 8px;
}
.mod-why { flex-basis: 100%; white-space: pre-wrap; }
.mod-why mark { background: #ffd54f; color: #000; }
```

- [x] **Step 4: Run tests, typecheck and build**

Run: `cd apps/extension && npx vitest run && npx tsc --noEmit && npm run build`
Expected: PASS (34 tests); `dist/` holds `manifest.json`, `background.js`, `content.js`, `options.js`, `options.html`, `content.css`.

- [x] **Step 5: Commit**

```bash
git add apps/extension/src apps/extension/static
git commit -m "feat(extension): YouTube content script with blur overlay, Why? and options page"
```

### Task 14: Extension CI job, README and spec note

**Files:**
- Modify: `.github/workflows/ci.yml`, `docs/spec/10-developer-console.md`
- Create: `apps/extension/README.md`

- [x] **Step 1: CI job**

Append to `.github/workflows/ci.yml` under `jobs:`:

```yaml
  extension:
    runs-on: ubuntu-latest
    defaults: { run: { working-directory: apps/extension } }
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with: { node-version: "24", cache: npm, cache-dependency-path: apps/extension/package-lock.json }
      - run: npm ci
      - run: npm run typecheck
      - run: npm test
      - run: npm run build
      - uses: actions/upload-artifact@v4
        with: { name: extension-dist, path: apps/extension/dist, retention-days: 14 }
```

- [x] **Step 2: README**

`apps/extension/README.md`:

````markdown
# Moderation API demo extension (Chrome, Manifest V3)

A showcase client for the moderation API. On YouTube watch pages it sends visible comments to the API and blurs those whose `recommended_action` meets your sensitivity, showing the label, severity, **Why?** (the words behind the decision) and **Show anyway**. It is a demo client, not part of the API SLA.

## Build

```bash
cd apps/extension
npm ci
npm test && npm run typecheck
npm run build        # writes dist/
```

## Install (unpacked)

1. Open `chrome://extensions`, switch on **Developer mode**, choose **Load unpacked** and select `apps/extension/dist`.
2. Open the extension's **Options**: enter the API URL, an API key from the console Keys page, a sensitivity and the languages. Saving asks Chrome for permission to reach that API URL.
3. Open a YouTube video and scroll to the comments.

## Privacy and security

- Comment text goes only to the API URL you configure, from the extension's service worker; the extension stores no comment text.
- The API key is kept in `chrome.storage.local` of this browser profile.
- Thread requests carry an opaque author id (a SHA-256 prefix of the visible handle), never the handle.
- Comment text is rendered with DOM text nodes, never as HTML.

## Limits

- Each comment is one request (two in flight). The key's rate limit (60/min by default) and the per-address limit apply; `429` responses are retried after `Retry-After`.
- YouTube's page structure changes. All selectors are in `src/lib/youtube.ts` (`SELECTORS`); if comments stop being picked up, update them there.
- Reply chains with three or more new replies use `/v1/moderate/thread` when the API has thread detection; otherwise each reply is moderated on its own.
````

- [x] **Step 3: Spec note**

In `docs/spec/10-developer-console.md`, at the end of the Chrome extension section, add:

```markdown
<!-- added during Phase 7 -->
Implementation notes: the options page also takes the **API URL** (the code cannot know the deployment) and requests a host permission for that origin at save time; only `https` (or `http://localhost`) is accepted. The service worker is the only component that calls the API, so the API's CORS stays restricted to the console. Sensitivity ranks `allow < flag < limit < remove = escalate` (unknown actions count as `flag`); the language filter uses `language_detected`. "Batch up to 20" means a batch of up to 20 comments is sent as single `/v1/moderate/text` calls, two at a time, with `429` retried after `Retry-After` (the API has no batch endpoint). The content script matches `https://www.youtube.com/*` and acts on `/watch` only (YouTube navigates without page loads). Thread messages use an opaque `author_id` (SHA-256 prefix of the handle) and `reply_to` = the top comment; when `/v1/moderate/thread` answers 404 or 503 the messages are moderated singly. "Why?" uses the response's spans, or polls `GET /v1/requests/{id}/explanation` for pending text explanations, converting code-point offsets to UTF-16.
```

- [x] **Step 4: Run checks**

Run: `cd apps/extension && npm ci && npm test && npm run typecheck && npm run build`
Expected: PASS; `dist/` produced.

- [x] **Step 5: Commit**

```bash
git add .github/workflows/ci.yml apps/extension/README.md docs/spec/10-developer-console.md
git commit -m "ci(extension): build and test the Chrome extension; document it"
```

---

## Track E — Release documents

### Task 15: OWASP API Security Top 10 review (`docs/security-review.md`)

**Files:**
- Create: `docs/security-review.md`
- Modify: `docs/spec/13-privacy-security.md` (link)

**Interfaces:**
- Consumes: the code as it is on the branch; tests from Tasks 8–9 and earlier phases; `docs/security/dependency-audit.md` (Task 10); extension (Tasks 11–14).

This is a reading task. For **every row** below, open the cited file and test and confirm the statement is true of the current code. If a statement is false, change the row's status (**met / partial / not met**) and add a finding; never keep a row you did not verify. Add a finding for anything else you notice. Cite `path:line` as it is after your reading (line numbers in this plan are not given because earlier phases move them).

- [x] **Step 1: Write the review from the code**

Create `docs/security-review.md` with this structure and content, adjusted to what the code shows:

```markdown
# Security review — OWASP API Security Top 10 (2023)

Reviewed: <date>, branch `phase7-benchmark-release` at `<git sha>`. Reviewer: <agent or person>. Scope: `apps/api` (deployed API), `apps/console` (deployed console), `apps/extension` (demo client). Method: code reading plus the tests named in each row; dependency audit in `docs/security/dependency-audit.md`.

Status: **met** (control present and tested), **partial** (present with a gap noted in Findings), **not met**.

| # | risk | how this API addresses it | evidence (code / tests) | status |
| --- | --- | --- | --- | --- |
| API1 | Broken object level authorization | Every lookup of a request, explanation or feedback target is filtered by the calling key (`api_key_id`); keys are filtered by the console user; other owners' objects answer 404, not 403, so ids cannot be probed. | `routers/requests.py`, `routers/feedback.py`, `routers/keys.py`; `test_explanation_of_another_keys_request_is_404`, `test_api1_feedback_on_another_keys_request_is_404`, `test_cannot_revoke_other_users_key`, Phase 3 deletion tests | |
| API2 | Broken authentication | Keys: 32 base62 characters (`secrets.choice`), stored as SHA-256 with an 11-char lookup prefix, compared with `hmac.compare_digest`; revoked keys 401 `key_revoked`. Console JWTs: HS256 with the project secret or asymmetric keys from the Supabase JWKS, audience `authenticated`. Per-address limit (200/min) in front of auth slows key guessing. | `auth.py`, `auth_console.py`, `ratelimit.py`; `test_auth.py`, `test_keys.py`, `test_console_jwks.py`, `test_api2_*`, `test_ip_ratelimit.py` | |
| API3 | Broken object property level authorization | Responses are Pydantic `response_model`s: no `key_hash`, `user_id`, `artifact_uri` or probe texts; request models accept only declared fields. `/v1/models/active` whitelists metrics keys. | `schemas/*.py`, `routers/models.py` (`public_metrics`); `test_api3_key_responses_never_carry_hashes`, `test_active_models_are_public_and_whitelisted` | |
| API4 | Unrestricted resource consumption | Limits before any model call: text 10,000 chars, image 5 MB (and dimension cap — verify), caption 2,000, thread 200 messages; per-key token bucket (default 60/min); per-address bucket (200/min); detector timeouts (`DETECTOR_TIMEOUT_S`, `IMAGE_DETECTOR_TIMEOUT_S`); explanations computed after the response. | `routers/moderate.py`, `settings.py`, `ratelimit.py`, `detectors/registry.py`; `test_errors.py`, `test_ratelimit.py`, `test_ip_ratelimit.py`, image/thread limit tests | |
| API5 | Broken function level authorization | API keys cannot call console endpoints and console JWTs cannot call moderation endpoints; roles `developer < reviewer < admin` enforced server-side on `/v1/review/*` and `/v1/models/*` (except the public `/v1/models/active`). | `auth_console.py` (`require_role`), `routers/review.py`, `routers/models.py`; `test_api_key_cannot_manage_keys`, `test_api2_console_jwt_is_not_an_api_key`, `test_roles.py`, `test_admin_listing_still_needs_a_console_session` | |
| API6 | Unrestricted access to sensitive business flows | Sensitive flows: key creation (console session required), feedback (key required), review decisions (reviewer role, audited), promotion (admin role, gates, audited). | `routers/keys.py`, `routers/feedback.py`, `services/governance.py`, `services/audit.py` | |
| API7 | Server-side request forgery | The API never fetches a URL supplied by a client: images arrive as bytes (multipart or base64); outbound calls go only to configured hosts (Supabase JWKS from `SUPABASE_URL`, Hugging Face artifacts at start, `IMAGE_DETECTOR_URL` if set). | `routers/moderate.py`, `auth_console.py`, `scripts/fetch_artifacts.py`, `detectors/registry.py` | |
| API8 | Security misconfiguration | CORS allow-list from `CORS_ORIGINS` (console only); errors are problem+json without stack traces; raw text not logged at INFO; container runs as non-root `appuser`; secrets only from environment, `.env` git-ignored; OpenAPI public by design with no real keys. | `main.py`, `errors.py`, `Dockerfile`, `.gitignore`; `test_cors.py`, `test_api8_*`, `test_unexpected_500` | |
| API9 | Improper inventory management | One public version (`/v1`), OpenAPI generated from code, deployments listed in `docs/deploy.md`; no undocumented or old API versions are deployed. | `docs/spec/02-api-contract.md`, `docs/deploy.md`, `/openapi.json` | |
| API10 | Unsafe consumption of APIs | Third-party inputs: Supabase JWKS (signature-verified tokens), Hugging Face model artifacts (version checked against the active row when `ENFORCE_ACTIVE_VERSION=true`), images (re-decoded with Pillow, never passed raw to OCR). The extension treats YouTube page text as data (DOM text nodes only). | `auth_console.py`, `scripts/fetch_artifacts.py`, Phase 3 `ENFORCE_ACTIVE_VERSION` check, `detectors/image_clip.py`, `apps/extension/src/lib/overlay.ts`; `test_enforce_version.py`, overlay `renderSpans` test | |

## Spec 13 checklist

| requirement (spec 13) | status | evidence |
| --- | --- | --- |
| Keys 32 base62, SHA-256 at rest, constant-time compare, shown once | | `auth.py`, `routers/keys.py` |
| Console JWTs verified; roles enforced server-side on `/v1/keys`, `/v1/review`, `/v1/models` | | `auth_console.py`, routers |
| Rate limiting per key; per-IP 200/min in front of auth | | `ratelimit.py` |
| Input limits before any model call; images re-decoded with Pillow | | `routers/moderate.py`, image detector |
| No LLM in the request path | | `detectors/` |
| Dependencies pinned (`requirements.lock`); `pip-audit` / `npm audit` weekly in CI | partial: lock audited, Docker still installs from `pyproject.toml` | `.github/workflows/security.yml`, `docs/security/dependency-audit.md` |
| Secrets only via environment; `.env` ignored; CI secrets encrypted | | `settings.py`, `.gitignore`, workflows |
| CORS restricted to the console origin; API docs public without secrets | | `main.py`, `test_api8_openapi_contains_no_real_keys` |
| Containers non-root; read-only artifact mount | partial: `/app/artifacts` is owned by `appuser` because artifacts are downloaded at start | `Dockerfile` |
| Logs never contain raw text at INFO; DEBUG disabled in prod | | `services/logging.py`, `test_api8_raw_text_is_not_logged_at_info` |
| Retention purge, deletion endpoint, `store_inputs=false` | | Phase 3 `services/retention.py`, tests |

## Extension (demo client)

| control | status | evidence |
| --- | --- | --- |
| Least permissions: `storage` only; API host permission requested at runtime for the configured origin | | `apps/extension/manifest.json`, `src/manifest.test.ts`, `src/options.ts` |
| API calls only from the service worker; messages from other extensions ignored (`sender.id` check) | | `src/background.ts` |
| Comment text rendered as text nodes, never HTML | | `src/lib/overlay.ts`, `overlay.test.ts` |
| No comment text stored; key in `chrome.storage.local` | | `src/background.ts`, `src/options.ts` |
| `https` required for the API URL (except localhost) | | `src/lib/settings.ts`, `settings.test.ts` |

## Findings

Each finding: id, risk item, description, severity (low / medium / high, reviewer's judgement, stated as such), decision (fix / accept / owner decision), status.

Check these candidates against the code and keep the ones that hold:

- **F1 (API2)** Revocation is cached: `KeyCache` keeps a valid key for `API_KEY_CACHE_SECONDS` (default 30) and is cleared only in the process that handled the revocation, so other processes or replicas accept a revoked key for up to that long.
- **F2 (API6)** No limit on the number of keys per user; a user can multiply the per-key rate limit by creating keys (the per-address limit bounds one machine). Owner decision on a cap.
- **F3 (API4)** `POST /v1/feedback`, `GET /v1/usage` and `GET /v1/requests/{id}/explanation` are not counted against the key's bucket (only the per-address limit applies).
- **F4 (API4)** The per-address and per-key buckets are in process memory (`RATE_LIMIT_BACKEND=memory`); with N replicas the limits are N times higher unless the Phase 6 Postgres backend is used. Behind a proxy that hides client addresses the per-address limit becomes one shared bucket (see the Task 18.1 check result).
- **F5 (API10)** `scripts/fetch_artifacts.py` downloads the head of the Hugging Face repository without a pinned revision or checksum; integrity relies on `ENFORCE_ACTIVE_VERSION` comparing `version.txt`.
- **F6 (spec 13)** Artifact directory is writable by the app user (download at start) rather than a read-only mount.
- **F7 (spec 13)** Docker image installs from `pyproject.toml` ranges, not from `requirements.lock`.
- **F8 (API4)** Image dimension cap (4096 × 4096, spec 13): confirm it is enforced before OCR; if not, record as a finding.

## Dependency audit

Summary of `docs/security/dependency-audit.md` on the review date: number of open findings per component, or "pending: first CI run".
```

Fill the status column of every table from your reading. Where a statement in the "how" column is not what the code does, rewrite it to what the code does.

- [x] **Step 2: Link it from spec 13**

In `docs/spec/13-privacy-security.md`, after the line about the security review checklist, add: `<!-- added during Phase 7 --> Completed in \`docs/security-review.md\`; findings carry a decision and status.`

- [x] **Step 3: Commit**

```bash
git add docs/security-review.md docs/spec/13-privacy-security.md
git commit -m "docs: OWASP API Top 10 security review from the code"
```

### Task 16: Quickstart, outside-developer test protocol, report skeleton, presentation outline

**Files:**
- Create: `docs/quickstart.md`, `docs/release/outside-developer-test.md`, `docs/final-report.md`, `docs/presentation-outline.md`, `docs/phase-reports/phase7.md`
- Modify: `README.md` (links), `docs/superpowers/plans/README.md` (Phase 7 row)

**Interfaces:**
- Consumes: spec 02 (endpoints, errors, limits); console pages; Tasks 4–15 outputs.

These documents carry no measured numbers; every result is **pending** with the file it will come from.

- [x] **Step 1: Quickstart for an outside developer**

Create `docs/quickstart.md`:

````markdown
# Quickstart: moderate text in 10 minutes

> **Before you start** (filled in by the project owner before sharing):
> - Console: `$CONSOLE_URL` = …
> - API: `$API_BASE_URL` = …

## 1. Get a key

1. Open the console at `$CONSOLE_URL` and sign in (Google or email link).
2. Open **Keys**, choose **Create key**, copy the key. It is shown once.
3. Export it: `export MODERATION_API_KEY=mk_test_…` (PowerShell: `$env:MODERATION_API_KEY="mk_test_…"`).

## 2. Send your first request

```bash
curl -X POST "$API_BASE_URL/v1/moderate/text" \
  -H "Authorization: Bearer $MODERATION_API_KEY" \
  -H "content-type: application/json" \
  -d '{"text": "you are all idiots", "language": "auto"}'
```

Python:

```python
import os, requests

r = requests.post(
    f"{os.environ['API_BASE_URL']}/v1/moderate/text",
    headers={"Authorization": f"Bearer {os.environ['MODERATION_API_KEY']}"},
    json={"text": "you are all idiots", "language": "auto"},
    timeout=10,
)
r.raise_for_status()
d = r.json()["decision"]
print(d["label"], d["confidence"], d["recommended_action"])
```

JavaScript (Node 18+):

```js
const res = await fetch(`${process.env.API_BASE_URL}/v1/moderate/text`, {
  method: "POST",
  headers: { Authorization: `Bearer ${process.env.MODERATION_API_KEY}`, "content-type": "application/json" },
  body: JSON.stringify({ text: "you are all idiots", language: "auto" }),
});
const { decision } = await res.json();
console.log(decision.label, decision.recommended_action);
```

## 3. Read the response

- `decision.label`: `hate`, `offensive`, `harassment` or `neutral`; `decision.scores` has all four.
- `decision.recommended_action`: `allow`, `flag`, `limit`, `remove` or `escalate`. It is advice; your platform decides.
- `language_detected`: `en`, `ur` or `ur-Latn` (Roman Urdu).
- `explanation.spans`: the words behind the decision. If `explanation.method` is `pending`, poll `GET /v1/requests/{request_id}/explanation` every 0.5–1 s until `status` is `ready`. Offsets are Unicode code points (in JavaScript, convert from UTF-16 indices).
- `request_id` and `model_version`: quote them when reporting a problem.

## 4. Handle errors

Errors are `application/problem+json` with `type`, `title`, `status`, `detail` and `request_id`.

| status | type | what to do |
| --- | --- | --- |
| 400 | `validation_error` | fix the body; `errors` lists the fields |
| 401 | `unauthorized` / `key_revoked` | check the `Authorization: Bearer` header and the key |
| 413 | `payload_too_large` | text over 10,000 characters (image over 5 MB, thread over 200 messages) |
| 415 | `unsupported_media_type` | images must be PNG, JPEG or WEBP |
| 422 | `unsupported_language` | `language` must be `auto`, `en`, `ur` or `ur-Latn` |
| 429 | `rate_limited` | wait `Retry-After` seconds, then retry; each key allows 60 requests per minute by default, and each client address 200 |
| 503 | `detector_unavailable` | retry later |

## 5. Report a wrong label

```bash
curl -X POST "$API_BASE_URL/v1/feedback" -H "Authorization: Bearer $MODERATION_API_KEY" \
  -H "content-type: application/json" \
  -d '{"request_id": "req_…", "correct_label": "neutral", "note": "sarcasm"}'
```

## 6. More

- Full reference: `$API_BASE_URL/docs`.
- Images: `POST /v1/moderate/image` (multipart `image`, optional `caption`). Threads: `POST /v1/moderate/thread` (2–200 messages), if enabled on this deployment.
- Model quality, bias and the benchmark: the console **Evaluation** page.
````

- [x] **Step 2: Outside-developer test protocol**

Create `docs/release/outside-developer-test.md`:

```markdown
# Outside-developer integration test (Phase 7 exit criterion)

Goal (spec 14): "An outside developer integrates from the docs alone in under 30 minutes (timed)."

## Participant

A developer who has not worked on this project and has not seen the code. Record their background in one line (e.g. "backend developer, Python, 3 years"), not their name, unless they agree to be named.

## Material given

Only: the link to `docs/quickstart.md` (with the "Before you start" box filled in) and the console URL. No verbal help; answer only "it's in the docs" or stop the clock if they are blocked (record where).

## Task

Write a small program, in a language of their choice, that:

1. reads these five lines from a file (one text per line):
   - `What a lovely video, thanks for sharing!`
   - `you are such an idiot`
   - `bohat acha video hai`
   - `tum pagal ho`
   - `یہ ویڈیو بہت اچھی ہے`
2. sends each to `POST /v1/moderate/text`,
3. prints `language_detected`, `decision.label` and `decision.recommended_action` for each,
4. waits and retries when it gets `429`,
5. sends one `POST /v1/feedback` for a label they disagree with.

## Timing sheet

| step | started (hh:mm) | finished (hh:mm) | blocked? where |
| --- | --- | --- | --- |
| opened the quickstart | | | |
| account and key created | | | |
| first successful request | | | |
| all five texts printed | | | |
| 429 handling written | | | |
| feedback sent | | | |

Total minutes: ____ (pass: < 30). Observer: ____. Date: ____.

## Debrief (5 minutes, after the clock stops)

- What was unclear or missing in the docs?
- What did you expect the API to do differently?

Every doc problem found becomes an edit to `docs/quickstart.md` in the same week; record the commit here.
```

- [x] **Step 3: Final report skeleton**

Create `docs/final-report.md`:

```markdown
# Multilingual content-moderation API — final report

Status: skeleton. Every number is **pending** until copied from the named source file; nothing is estimated.

## Abstract
Pending (written last).

## 1. Problem and goals
Source: `Project-Proposal.pdf`, `docs/spec/00-overview.md`.

## 2. Architecture
Source: `docs/spec/01-architecture.md`. Figure: component diagram (request path, detectors, console, extension).

## 3. Data
Datasets, sizes and manifest hashes: `ml/data/manifests/*.sha256`. Own data collection, ethics and labelling: `docs/spec/13-privacy-security.md`, `ml/moderation_ml/label/guideline.md`, `docs/phase-reports/phase1.md`. Inter-annotator κ: pending (source: `label/agreement.py` output).

## 4. Models
Text (XLM-R, ONNX int8), baseline (TF-IDF + LR), images (OCR + CLIP fusion), threads (graph rules). Sources: `docs/spec/05-text-detector.md`, `07`, `06`, phase reports 1, 4, 5.

## 5. Evaluation
Per-language macro-F1, confusion matrix, per-dataset results: pending (source: active version `metrics.json`, `docs/model-card.md`).

## 6. Robustness and bias
Adversarial drop per attack; identity-template FPR per group: pending (source: `metrics.json` `robustness`, `bias`; `docs/phase-reports/phase2.md`).

## 7. External benchmark
Table for Detoxify, Llama Guard 3, ShieldGemma, baseline and ours on the same items: pending (source: `docs/benchmark/<date>.md`). Label mapping and caveat: copied from the same file. Price sources for cost: pending (owner).

## 8. Human review and governance
Review cycle, κ between reviewers, shadow report, promotion and rollback: pending (source: `docs/phase-reports/phase3.md`).

## 9. Platform and operations
Latency (k6), deployment, observability, cost: pending (sources: `infra/k6/results/`, `docs/phase-reports/phase1.md`, `phase6.md`).

## 10. Security and privacy
Source: `docs/security-review.md`, `docs/security/dependency-audit.md`.

## 11. Developer experience
Outside-developer test: pending (source: `docs/release/outside-developer-test.md`). Chrome extension demo: pending (source: Phase 7 report).

## 12. Limitations and future work
Source: `docs/model-card.md` (Limitations), spec 14 "Optional extensions".

## References
Pending: cite each dataset and external model from its own page or paper.
```

- [x] **Step 4: Presentation outline**

Create `docs/presentation-outline.md`:

```markdown
# Final presentation outline

Each slide names where its content comes from. No number appears on a slide unless it is in that source.

1. Title — project name, team, date.
2. The problem — harmful content in English, Urdu and Roman Urdu; why existing moderators miss Roman Urdu (source: proposal).
3. What we built — one API, three inputs (text, image, thread), explanations, console, extension (source: spec 00, 01).
4. Architecture — diagram (source: spec 01).
5. Data and labelling — datasets table and κ (source: report §3).
6. Results per language — macro-F1 table (source: model card).
7. Robustness and bias — two small tables (source: model card).
8. Benchmark — the five-system table with latency and cost; state the mapping caveat (source: `docs/benchmark/<date>.md`).
9. Live demo 1 — console playground: text with highlighted words, an image with regions.
10. Live demo 2 — Chrome extension on a YouTube watch page: blurred comment, Why?, Show anyway.
11. Live demo 3 — `/evaluation` page.
12. Governance — review queue, shadow, promotion (source: Phase 3 report).
13. Security and privacy — OWASP review summary (source: `docs/security-review.md`).
14. Developer experience — outside-developer time (source: test sheet).
15. Limitations and next steps (source: model card, spec 14).

Backup: a screen recording of demos 1–3 in case the network fails (owner records it during Task 18.7).
```

- [x] **Step 5: Phase report and links**

Create `docs/phase-reports/phase7.md`:

```markdown
# Phase 7 report: benchmark, security, release

Working record. Every value is copied from a produced file or marked **pending**.

Plan: `docs/superpowers/plans/2026-12-10-phase7-benchmark-release.md`. Specs: 12, 13, 10.

| exit criterion (spec 14) | status | evidence |
| --- | --- | --- |
| Benchmark table for Detoxify, Llama Guard 3, ShieldGemma, baseline, ours — same test set and adversarial suite, latency and cost | pending | `docs/benchmark/<date>.md` |
| Model card generated and published on `/evaluation` | pending | `docs/model-card.md`, console `/evaluation` |
| OWASP API checklist completed; `pip-audit`/`npm audit` clean or triaged | pending | `docs/security-review.md`, `docs/security/dependency-audit.md` |
| Chrome extension demo works on a live YouTube page | pending | screen recording (owner) |
| Outside developer integrates from the docs alone in < 30 minutes | pending | `docs/release/outside-developer-test.md` |
| Final report and presentation | pending | `docs/final-report.md`, `docs/presentation-outline.md` |

## Benchmark runs

| system | where it ran | run file | status |
| --- | --- | --- | --- |
| ours | pending | `ml/artifacts/benchmark/runs/ours.json` | pending |
| baseline | pending | `…/baseline.json` | pending |
| detoxify | pending | `…/detoxify.json` | pending |
| llama_guard_3 | pending (owner GPU) | `…/llama_guard_3.json` | pending |
| shieldgemma | pending (owner GPU) | `…/shieldgemma.json` | pending |

## Per-address limit behind the deployment proxy

Pending (Task 18.1 result).

## Extension live demo

Pending (Task 18.7): date, video, selectors that needed changes.

## Known gaps

- (filled during the phase)
```

In `README.md`, add a short "Release documents" list at the end linking `docs/quickstart.md`, `docs/model-card.md`, `docs/security-review.md`, `apps/extension/README.md` and `docs/final-report.md`.

In `docs/superpowers/plans/README.md`, set the Phase 7 row to `` `2026-12-10-phase7-benchmark-release.md` `` with status `in progress`.

- [x] **Step 6: Commit**

```bash
git add docs/quickstart.md docs/release/outside-developer-test.md docs/final-report.md docs/presentation-outline.md docs/phase-reports/phase7.md README.md docs/superpowers/plans/README.md
git commit -m "docs: quickstart, outside-developer test, final report and presentation skeletons"
```

## Track F — Runs and exit

### Task 17: CPU benchmark runs and a first model card (agent, laptop)

Needs on the laptop: `data/processed/*.jsonl`, the active text artifact (folder whose `version.txt` is the active version; usually `data/artifacts/text/`), `ml/artifacts/baseline/`. Needs network once, for the Detoxify download. If the data or artifacts are missing, stop and record "blocked: <what is missing>" in `docs/phase-reports/phase7.md`.

- [x] **Step 1: Record the hardware**

Run: `ml/.venv/Scripts/python -c "import platform; print(platform.processor())"` and use the output (with "laptop CPU") as `--hardware`.

- [x] **Step 2: Run the three CPU systems**

Run the three `run` commands from section 1 of `docs/benchmark-runbook.md` (baseline, ours, detoxify), each with `--hardware "<output of Step 1>, laptop CPU"`. If `pip install -e "ml[bench]"` or the Detoxify checkpoint download fails (no network), skip Detoxify and record it as pending.

Expected: each prints a JSON summary; `ml/artifacts/benchmark/runs/{baseline,ours,detoxify}.json` exist.

- [x] **Step 3: Combine without prices**

Run: `ml/.venv/Scripts/python -m moderation_ml.eval.benchmark_external combine ml/artifacts/benchmark/runs/*.json --date $(date +%F)`
Expected: a table with cost **pending** for every row and `llama_guard_3`, `shieldgemma` rows **pending**. Copy `<date>.json` and `<date>.md` to `docs/benchmark/`.

- [x] **Step 4: Render the model card**

Run: `ml/.venv/Scripts/python -m moderation_ml.eval.model_card --metrics <active artifact>/metrics.json --benchmark docs/benchmark/<date>.json --out docs/model-card.md`
If the Phase 1 labelling report (`docs/phase-reports/phase1.md`) lists κ per label printed by `label/agreement.py`, pass each as `--kappa label=value`; otherwise leave κ pending.

- [x] **Step 5: Update the Phase 7 report and commit**

Fill the "Benchmark runs" table in `docs/phase-reports/phase7.md` (where each ran, status). Check `git status`: only `docs/` files are staged — never `ml/artifacts/`.

```bash
git add docs/benchmark docs/model-card.md docs/phase-reports/phase7.md
git commit -m "docs: CPU benchmark runs and first generated model card"
```

### Task 18: Owner steps and Phase 7 exit — **OWNER**

- [ ] **18.1 Deploy and check the per-address limit.** Merge to `main` (Space redeploys). Check `curl "$API_BASE_URL/v1/models/active"` returns JSON. From the laptop run `for i in $(seq 1 210); do curl -s -o /dev/null -w "%{http_code}\n" "$API_BASE_URL/v1/usage"; done | sort | uniq -c` (expect 401s then 429s); within the same minute request `/v1/usage` once from a different network (e.g. a phone hotspot): **401** means client addresses are distinct (keep the limit); **429** means the proxy hides them — set the Space variable `IP_RATE_LIMIT_PER_MIN=0` and record finding F4 as accepted with that reason. Record the result in `docs/phase-reports/phase7.md`.
- [ ] **18.2 Licences.** On Hugging Face, open the pages of `meta-llama/Llama-Guard-3-8B` and `google/shieldgemma-2b`, confirm these are the intended models (note the exact ids), accept each licence, and create a read token.
- [ ] **18.3 ShieldGemma prompt file.** Copy the prompt template and the four policy texts (hate, harassment, dangerous content, sexually explicit) from the ShieldGemma model card into `data/benchmark/shieldgemma_prompt.json` as described in the runbook (placeholders `{user_content}` and `{policy}`). Not committed.
- [ ] **18.4 GPU runs.** Follow `docs/benchmark-runbook.md` section 2 on Colab or Kaggle for `llama_guard_3` and `shieldgemma`, using exactly the same `data/processed/*.jsonl` files as Task 17 (decide first whether the `own` comments may be uploaded; if not, all five systems must be rerun on the reduced set). Copy the two run files back.
- [ ] **18.5 Prices and combine.** For each system choose a cost basis (the published hourly price of the hardware it ran on, or an API price) and note the source page and date in `docs/phase-reports/phase7.md`. Run `combine` with all five runs and `--cost` for each; copy to `docs/benchmark/`; regenerate `docs/model-card.md` (runbook section 4); commit.
- [ ] **18.6 Publish.** Run `attach-metrics` against production for the active text version (runbook section 4); open the console `/evaluation` page and check the benchmark table and the model version.
- [ ] **18.7 Extension live demo.** Build `apps/extension` (or download the `extension-dist` CI artifact), load it unpacked, configure the production API URL and a key, open a YouTube video with comments, and check: flagged comments are blurred with label and severity; **Why?** shows highlighted words; **Show anyway** reveals the text; no console errors. Record a screen capture (also the presentation backup). If comments are not picked up, note which element names the page uses now so `SELECTORS` can be updated.
- [ ] **18.8 Outside-developer test.** Fill the "Before you start" box in `docs/quickstart.md`, run `docs/release/outside-developer-test.md`, record the timing sheet, and fix doc problems it reveals.
- [ ] **18.9 Audit triage.** Read the latest `security` workflow run; decide every open row in `docs/security/dependency-audit.md` and every finding in `docs/security-review.md` marked "owner decision".
- [ ] **18.10 Report, presentation, gates.** Complete `docs/final-report.md` and the slides from `docs/presentation-outline.md`. Tick the Phase 7 boxes in `docs/spec/14-roadmap-gates.md` that are met (leave others open with a one-line reason); set Phase 7 to `done` in `docs/superpowers/plans/README.md`; commit.

---

## Phase 7 exit checklist

- [ ] Benchmark table for all five systems on the same items and adversarial suite, with latency and cost (Tasks 1–4, 17, 18.2–18.5)
- [ ] Model card generated and published on `/evaluation` (Tasks 5–7, 17, 18.6)
- [ ] OWASP API checklist completed; `pip-audit`/`npm audit` clean or triaged (Tasks 8–10, 15, 18.9)
- [ ] Chrome extension demo on a live YouTube page (Tasks 11–14, 18.7)
- [ ] Outside developer integrates from the docs in < 30 minutes (Task 16, 18.8)
- [ ] Final report and presentation (Task 16, 18.10)

## Self-review notes

- Spec 12 coverage: five systems with the spec's Hub ids and mappings (T1, T3); same test items and adversarial suite enforced by hashes (T4 `combine`); macro-F1 per language, identity FPR, mean adversarial drop, median latency, cost per 1,000 (T4); output `ml/artifacts/benchmark/<date>.json` + markdown table (T4), copied to `docs/benchmark/` for the report; caveat recorded (T4, T5, T7); model card with all spec sections (T5); console `/evaluation` renders the same data via `GET /v1/models/active` (T6, T7).
- Spec 13 coverage: per-IP 200/min in front of auth (T8); lock + weekly `pip-audit`/`npm audit` (T10); OWASP review in `docs/security-review.md` (T15) backed by tests (T8, T9) and earlier phases' tests; known gaps listed as findings rather than hidden.
- Spec 10 coverage (extension): MV3, TypeScript, no framework (T11); options key / sensitivity / languages (+ API URL, decision 13) (T11, T13); `MutationObserver`, batches of ≤ 20 debounced 500 ms (T11, T13); `/v1/moderate/text` per comment and `/v1/moderate/thread` for ≥ 3 replies with fallback (T12, T13); blur overlay with label, severity, Why?, Show anyway (T13); no comment storage, key in `chrome.storage.local` (T12, T13); documented as a demo (T11 manifest, T14 README).
- Spec 14 Phase 7 exit criteria map one-to-one to the exit checklist above; the live-YouTube demo, GPU runs, licences, prices, the outside-developer test and the report are owner steps (T18).
- Names used across tasks: `SYSTEMS` order `ours, baseline, detoxify, llama_guard_3, shieldgemma` (Python T3, TypeScript T7); run JSON keys (T4) read by `markdown_table` (T4), `render_model_card` (T5) and `benchmarkRows` (T7: `macro_f1.overall|en|ur|ur-Latn`, `identity_fpr`, `adversarial_mean_drop`, `latency_ms.median`, `cost_per_1k_usd`, `hardware`); `GET /v1/models/active` item keys `detector, model_version, activated_at, metrics` (T6) match `ActiveModel` (T7); extension `Verdict` fields (T11) produced by `toVerdict` (T12) and read by `applyVerdict` (T13); messages `moderate | moderate_thread | explain` (T11) handled in `handle` (T12) and sent by `content.ts` (T13).
