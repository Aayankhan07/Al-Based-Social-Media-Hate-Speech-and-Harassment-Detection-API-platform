# 01 — Architecture

## System diagram

```
Clients
  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
  │ Developer console│  │ Chrome extension │  │ Third-party apps │
  │ (Next.js)        │  │ (showcase)       │  │                  │
  └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘
           │   HTTPS, Authorization: Bearer <api key>   │
           └────────────────────┬───────────────────────┘
                                ▼
  ┌───────────────────────────────────────────────────────────────┐
  │ Moderation API (FastAPI)                                       │
  │  auth → rate limit → validate → normalise → detector → policy  │
  │  → explanation → log → respond                                 │
  │  /v1/moderate/text  /v1/moderate/image  /v1/moderate/thread    │
  │  /v1/feedback  /v1/usage  /v1/keys  /health  /metrics          │
  └───────┬───────────────────┬──────────────────┬────────────────┘
          │                   │                  │
  ┌───────▼───────┐  ┌────────▼───────┐  ┌───────▼────────┐
  │ Text detector │  │ Image detector │  │ Thread detector│   detector plug-ins
  │ (XLM-R ONNX)  │  │ (OCR + CLIP)   │  │ (text + graph) │   same interface
  └───────────────┘  └────────────────┘  └────────────────┘
          │
  ┌───────▼──────────────────────────────────────────────────────┐
  │ Postgres: api_keys, requests, feedback, review_items,         │
  │           model_versions, usage                               │
  └──────────────────────────────────────────────────────────────┘
```

## Components

| Component | Location | Responsibility | Depends on |
| --- | --- | --- | --- |
| API service | `apps/api/moderation_api/` | HTTP endpoints, auth, rate limiting, policy, logging, OpenAPI | detectors, database |
| Detector plug-ins | `apps/api/moderation_api/detectors/` | Load a model artifact, predict, explain, report health | model artifacts (local files or downloaded) |
| Policy engine | `apps/api/moderation_api/policy.py` | label + scores → severity + recommended action | nothing |
| Text normaliser | `apps/api/moderation_api/normalize.py` | Unicode cleanup, zero-width removal, leetspeak and transliteration mapping | nothing |
| Database layer | `apps/api/moderation_api/db/` | SQLAlchemy models, sessions, Alembic migrations | Postgres |
| ML pipeline | `ml/` | Download, clean, label, train, evaluate, export models | datasets, GPU (Colab/Kaggle) or CPU |
| Developer console | `apps/console/` | Sign-up, API keys, playground, usage, docs, review queue | public API only |
| Chrome extension | `apps/extension/` | Showcase client that blurs flagged YouTube comments | public API only |
| Infra | `infra/` | docker-compose, k6 load tests, Prometheus/Grafana config | Docker |

## Request pipeline (text)

1. **Auth** — read `Authorization: Bearer mk_...`; look up key by prefix, verify SHA-256 hash, reject revoked keys (401).
2. **Rate limit** — token bucket per key (default 60/min); on exhaustion return 429 with `Retry-After`.
3. **Validate** — Pydantic model; text 1–10,000 characters (413 if larger), language in `auto|en|ur|ur-Latn`.
4. **Language detection** — if `auto`, run `langid` (char n-gram model trained in `ml/`); result stored as `language_detected`.
5. **Normalise** — produce `normalized_text`; keep the original for span offsets.
6. **Detect** — `registry.get("text").predict(DetectorInput(...))`.
7. **Policy** — `policy.decide(label, scores, target_groups)` → `severity`, `recommended_action`, `policy_category`.
8. **Explain** — spans come from the detector; map offsets back to the original text.
9. **Log** — insert a `requests` row (no raw text unless the key has `store_inputs=true`); if `recommended_action in {escalate, remove}` or confidence below the review threshold, also insert a `review_items` row.
10. **Shadow** — if a shadow model version is active for this detector, run it asynchronously and log its output to `shadow_predictions`.
11. **Respond** — JSON per `02-api-contract.md`, with `latency_ms`.

Image and thread requests follow the same pipeline with their own detectors; the thread detector calls the text detector per message and then computes thread-level scores.

## Repository layout

```
apps/api/
  pyproject.toml
  moderation_api/
    __init__.py
    main.py              FastAPI app factory, routers, middleware
    settings.py          pydantic-settings; env vars documented in 11-infra
    errors.py            problem+json error types and handlers
    auth.py              API key issue/verify, dependency
    ratelimit.py         token bucket per key
    normalize.py         text normalisation
    langid.py            language detection wrapper
    policy.py            label/scores → severity/action
    schemas/             Pydantic request/response models (public contract)
      moderate.py  feedback.py  usage.py  keys.py  common.py
    routers/
      health.py  moderate.py  feedback.py  usage.py  keys.py
    detectors/
      base.py            Detector protocol, DetectorInput/Output, registry
      stub.py            deterministic stub used in tests and Phase 0
      text_onnx.py       XLM-R ONNX text detector (Phase 1)
      image_clip.py      OCR + CLIP image detector (Phase 5)
      thread.py          thread detector (Phase 4)
      explain.py         occlusion-based span attribution
    db/
      base.py  session.py  models.py
      migrations/        Alembic
    services/
      logging.py         request + review item persistence
      shadow.py          shadow prediction runner
  tests/
    conftest.py  test_health.py  test_moderate_text.py  ...
ml/
  pyproject.toml
  data/      download.py  schema.py  unify.py  split.py
  label/     guideline.md  export_for_labelling.py  agreement.py
  train/     baseline_tfidf.py  finetune_xlmr.py  langid_train.py
  eval/      evaluate.py  adversarial.py  bias.py  benchmark_external.py
  export/    to_onnx.py  quantize.py
  artifacts/ (ignored) exported models + metrics.json
apps/console/            Next.js app (see 10-developer-console.md)
apps/extension/          Chrome extension (see 10-developer-console.md, section Extension)
infra/
  docker-compose.yml  k6/  grafana/  prometheus/
```

## Key design decisions

- **ONNX Runtime for serving.** Fine-tuned transformers are exported to ONNX and int8-quantised so CPU inference fits the free tier. The training stack (PyTorch) is not a runtime dependency of the API.
- **Occlusion explanations.** Spans are attributed by re-scoring the text with each token masked. Model-agnostic, works on ONNX, cost = one batched forward pass per request. Good enough for v1; integrated gradients is a later upgrade behind the same `explain()` function.
- **Postgres only.** No Redis in v1; the rate limiter is in-process. When the API runs with more than one replica, switch `RATE_LIMIT_BACKEND=postgres` (implemented in Phase 6).
- **Synchronous inference, bounded.** Requests are handled synchronously with a per-request timeout of 5 s; image requests 15 s.
- **One container per detector is the upgrade path, not the start.** v1 runs all detectors in the API process. Phase 6 splits heavy detectors into separate containers behind the same registry interface (HTTP-backed detector).
