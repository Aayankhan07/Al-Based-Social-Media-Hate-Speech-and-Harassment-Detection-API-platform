# 11 — Infrastructure, DevOps and observability

## Local development

`infra/docker-compose.yml` services:

| service | image | ports | notes |
| --- | --- | --- | --- |
| `db` | `postgres:16-alpine` | 5432 | volume `pgdata`; `POSTGRES_DB=moderation` |
| `api` | built from `apps/api/Dockerfile` | 8000 | mounts `./artifacts` read-only; env from `.env` |
| `console` | built from `apps/console/Dockerfile` | 3000 | Phase 1b |
| `image-detector` | built from `apps/api/Dockerfile.image` | 8001 | Phase 6; `HttpDetector` target |
| `prometheus` | `prom/prometheus:v3.0.1` | 9090 | Phase 6; <!-- added during Phase 6 --> pinned, not `latest`, so a rebuild cannot change behaviour |
| `grafana` | `grafana/grafana:11.4.0` | 3001 | Phase 6; pinned like Prometheus; dashboards in `infra/grafana/` |

<!-- added during Phase 6 --> Compose profiles: plain `up` starts `db`, `api`, `console`; `--profile image` adds `image-detector`; `--profile replicas` adds `api-b` (second API replica on port 8002, depends on a healthy `api` so migrations run once; set `RATE_LIMIT_BACKEND=postgres`); `--profile obs` adds `prometheus` (config `infra/prometheus/prometheus.yml`, or `PROMETHEUS_CONFIG=prometheus.space.yml` to scrape the Space; 15-day retention) and `grafana` (provisioning in `infra/grafana/provisioning/`). `Dockerfile.image` takes `ARG TORCH_INDEX` (CPU wheel index by default).

`make up` = `docker compose -f infra/docker-compose.yml up -d db`; `make dev` runs the API with autoreload against it.

## Environment variables (API)

| var | default | description |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql+psycopg://postgres:postgres@localhost:5432/moderation` | SQLAlchemy URL |
| `ENV` | `dev` | `dev`, `test`, `prod` |
| `LOG_LEVEL` | `INFO` | |
| `TEXT_DETECTOR` / `TEXT_MODEL_PATH` | `stub` / `./artifacts/text` | see 04 |
| `IMAGE_DETECTOR` / `IMAGE_MODEL_PATH` / `IMAGE_DETECTOR_URL` | `none` / `./artifacts/image` / `` | `HttpDetector` when URL set |
| `THREAD_DETECTOR` / `THREAD_DETECTOR_TIMEOUT_S` | `none` / `15` | `none`, `stub`, `v1` <!-- changed during Phase 4 --> |
| `LANGID_DETECTOR` / `LANGID_MODEL_PATH` | `heuristic` / `./artifacts/langid` | |
| `REQUIRE_DETECTORS` | `text` | comma list; `/health` 503 if any missing |
| `DETECTOR_TIMEOUT_S` / `IMAGE_DETECTOR_TIMEOUT_S` | `5` / `15` | |
| `ONNX_THREADS` | `2` | |
| `TEXT_MODEL_FILE` | `model.onnx` | `model.fp32.onnx` if int8 regressed |
| `TEXT_EXPLANATIONS` | `deferred` | `deferred` (spans via `GET /v1/requests/{id}/explanation`) or `sync` <!-- added during Phase 1 -->. Also controls whether image explanations (Grad-CAM regions) are deferred or computed inline <!-- added during Phase 5 --> |
| `RATE_LIMIT_DEFAULT_PER_MIN` | `60` | |
| `RATE_LIMIT_BACKEND` | `memory` | `memory` or `postgres` (Phase 6). <!-- added during Phase 6 --> `postgres` stores buckets in `rate_limit_buckets` (one atomic upsert per request, a single round trip); use it whenever more than one API process serves traffic |
| `RATE_LIMIT_TIMEOUT_S` | `5` | <!-- added during Phase 6 --> longest a `postgres` rate-limit check may take; on timeout or database error the request gets `503` `rate_limiter_unavailable` |
| `MAX_TEXT_CHARS` / `MAX_IMAGE_BYTES` / `MAX_THREAD_MESSAGES` | `10000` / `5242880` / `200` | |
| `REVIEW_SAMPLE_RATE` | `0.01` | |
| `ENFORCE_ACTIVE_VERSION` | `false` | `true` in prod |
| `SUPABASE_URL` / `SUPABASE_JWT_SECRET` | `` | console auth |
| `API_KEY_CACHE_SECONDS` | `30` | how long a valid API key is remembered per process (0 disables); revoking through the API clears it at once <!-- added during Phase 1 --> |
| `DB_POOL_SIZE` / `DB_MAX_OVERFLOW` | `20` / `30` | Postgres connection pool; no pre-ping, connections recycled after 300 s <!-- added during Phase 1 --> |
| `DETECTOR_SHARED_TOKEN` | `` | bearer token between the API and a detector server; required by the server when set <!-- added during Phase 6 --> |
| `IMAGE_MODEL_PATH` | `./artifacts/image` | image detector artifacts (`fusion_head.pt`), fetched from `HF_MODEL_REPO` when `IMAGE_DETECTOR=clip` <!-- added during Phase 5 --> |
| `IMAGE_DEVICE` | `cpu` | `cpu` or `cuda` (GPU deployment of the image detector); `cuda` fails at start if CUDA is unavailable <!-- added during Phase 6 --> |
| `EASYOCR_MODULE_PATH` | `/app/models/easyocr` in the image | baked easyocr models; when set, easyocr downloads are disabled <!-- added during Phase 5 --> |
| `INPUT_RETENTION_DAYS` | `30` | |
| `CORS_ORIGINS` | `http://localhost:3000` | |

`.env.example` in `apps/api/` lists all of them with defaults and is committed; `.env` is ignored.

## CI (`.github/workflows/ci.yml`)

Jobs on every push and PR:

1. `api`: Python 3.12; `pip install -e ".[dev]"`; `ruff check`; `ruff format --check`; `pytest -q --cov=moderation_api --cov-fail-under=85` with a Postgres service container (`postgres:16`), `DATABASE_URL` pointed at it, `TEXT_DETECTOR=stub`.
2. `ml`: `ruff`; `pytest ml/tests -q` (unit tests on schema/unify/normalise; no training).
3. `console` (from Phase 1b): `npm ci`; `npm run lint`; `npm run build`; `npx vitest run`.
4. `docker`: build `apps/api/Dockerfile` and run `GET /health` against the container with the stub detector.

`main` is protected: PR required, CI green required, one review required.

## Scheduled jobs

<!-- added during Phase 6 -->

| workflow | schedule (UTC) | command | secret |
| --- | --- | --- | --- |
| `purge-inputs.yml` (Phase 3) | 03:17 daily | `python -m moderation_api.cli purge-inputs` | `DATABASE_URL` |
| `usage-rollup.yml` | 00:27 daily | `python -m moderation_api.cli rollup-usage` | `DATABASE_URL` |

`rollup-usage` materialises every day after the `usage_daily` watermark up to yesterday (UTC), so missed nights are caught up. `rollup-usage --date D` redoes one finished day; it refuses `D` on or after today (a partial day would freeze a wrong count) and, when `D` is past the watermark, first materialises the pending days before it so no gap is left behind the watermark.

## Hosting (free tier first)

| stage | API | DB | Console | Artifacts |
| --- | --- | --- | --- | --- |
| Phase 1 | Hugging Face Spaces (Docker, CPU, 2 vCPU/16 GB) or Render free web service | Supabase free (500 MB) | Vercel free | Hugging Face Hub model repo (private), downloaded at container start |
| Phase 6 upgrade path | same image on a GPU host (Modal / RunPod / HF Spaces GPU) by changing env and the image-detector service | Supabase Pro if > 500 MB | same | same |

Artifacts are pulled at start by `scripts/fetch_artifacts.py` using `HF_TOKEN`; the image never contains weights.

## Observability (Phase 6)

- `prometheus-fastapi-instrumentator` exposes `/metrics`: request count, latency histogram by endpoint, in-flight; custom counters `moderation_label_total{endpoint,label}`, `detector_latency_seconds{detector}`, `detector_errors_total`, `rate_limited_total`, `review_items_created_total`.
  <!-- added during Phase 6 --> Scrape-time gauges for the dashboard: `review_queue_depth` (review items with status `pending`), `shadow_agreement_ratio{model_version}` and `shadow_predictions_count{model_version}` for versions in `shadow` status; read from the database at most every 30 s per replica, by one thread at a time (concurrent scrapes get the cached values; a failed read is not retried before the TTL).
  <!-- added during Phase 6 --> Labels: `detector_errors_total{detector}`, `review_items_created_total{reason}`, `rate_limited_total` (none). `moderation_label_total` and `review_items_created_total` are incremented when a `requests` / `review_items` row is inserted, so every endpoint and review path is counted. A corrupt image (415) is not a detector error.
  <!-- added during Phase 6 --> Code: `apps/api/moderation_api/observability.py`. Latency buckets (seconds): 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 5, 10, 15 for both HTTP and detector histograms. The library's in-progress gauge ignores the `registry` argument (v8.1.1), so `observability.py` subclasses its middleware to register that gauge itself.
- Grafana dashboard `infra/grafana/moderation.json`: RPS, p50/p95/p99 by endpoint, error rate, label distribution over time, review queue depth, shadow agreement.
- Alerts (Grafana rules): p95 text latency > 500 ms for 10 min; error rate > 2%; label distribution drift — share of `neutral` moves > 15 points vs 7-day mean (proxy for data drift).
  <!-- added during Phase 6 --> Files: `infra/grafana/moderation.json` (uid `moderation`), `infra/grafana/provisioning/{datasources,dashboards,alerting}/`. Alert rule uids `moderation-text-p95` (p95 of `http_request_duration_seconds{handler="/v1/moderate/text"}` over 5 min > 0.5 s for 10 min), `moderation-error-rate` (5xx share over 5 min > 0.02 for 5 min), `moderation-neutral-drift` (|neutral share 1 h − neutral share 7 d| > 0.15 for 30 min). No data = OK. The drift monitor series (`metrics_history`) is plotted on the dashboard through the `moderation-db` Postgres datasource until the Phase 7 `/evaluation` page exists.
- Drift monitor job (`ml/eval/drift.py`, weekly, manual trigger acceptable): sample 100 recent requests with stored input, export for relabelling, compute F1 against the active model, append to `metrics_history` table; plotted on `/evaluation`.
  <!-- added during Phase 6 --> Implemented as `ml/moderation_ml/eval/drift.py` (`make drift-sample`, `make drift-record DATE=YYYY-MM-DD`, `make drift-history`). Sample: up to 100 `text` requests with stored input from the last 7 days, served by the `active` text version, seeded by the sample date (`--date` when given), written to `data/drift/<date>/`; `sample` refuses to overwrite an existing `to_label.csv` unless `--force`. An empty sample writes nothing and exits with a message. Text cells starting with `=`, `+`, `-`, `@`, tab or CR are prefixed with `'` in `to_label.csv` (spreadsheet formula injection), so that column may differ from the stored text; `record` reads only `request_id` and `gold_label` and never the text column. `sample` prints counts and paths, never request text. The annotator file has no model label (blind relabel; `skip` drops a row). "F1 against the active model" = macro-F1 of the labels that version served vs the gold labels (same definition as `evaluate.py`). One `metrics_history` row per sample (`metric = drift_macro_f1`). Plotted on the Grafana dashboard until `/evaluation` exists (Phase 7).
- Structured JSON logs (`structlog`), one line per request with `request_id`, key prefix, endpoint, label, latency; never raw text at `INFO`.
  <!-- added during Phase 6 --> One line per HTTP request except `/health` and `/metrics`: `event="request"`, `level`, `timestamp`, `request_id`, `method`, `path`, `status`, `latency_ms`, and when known `key_prefix`, `endpoint`, `label` (`apps/api/moderation_api/logs.py`). Uvicorn's access log is off (`--no-access-log`).

## Load testing (`infra/k6/`)

`text.js`: ramp to 50 VUs over 1 min, hold 3 min, p95 < 300 ms and error rate < 1% as thresholds; `image.js` and `thread.js` similar with their own thresholds (p95 < 2 s, < 1.5 s). `make load` runs `text.js` against `API_BASE_URL`. Results (`summary.json`) are committed under `infra/k6/results/<date>/` and quoted in the evaluation page.

## Makefile targets

`make install`, `make up`, `make dev`, `make test`, `make lint`, `make fmt`, `make migrate`, `make load`, `make train-text`, `make export-text`, `make eval-text`.
