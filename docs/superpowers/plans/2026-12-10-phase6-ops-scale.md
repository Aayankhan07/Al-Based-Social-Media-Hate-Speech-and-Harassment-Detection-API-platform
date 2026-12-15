# Phase 6 — Operations and Scale Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the API operable and scalable: Prometheus `/metrics` with the spec 11 counters, structured JSON request logs, a Grafana dashboard and alert rules committed under `infra/`, a Postgres-backed rate limiter shared by API replicas, the image detector in its own container behind `HttpDetector`, `usage_daily` materialised nightly and read by `/v1/usage`, a weekly drift monitor writing `metrics_history`, and a documented GPU deployment of the image detector.

**Architecture:** `apps/api/moderation_api/observability.py` owns every Prometheus metric: HTTP metrics come from `prometheus-fastapi-instrumentator` in a registry per app; moderation counters live in one process-wide registry and are fed by SQLAlchemy `after_insert` listeners on `RequestRecord`/`ReviewItem` (so text, image, thread and Phase 3 feedback paths are all counted without touching routers), by `DetectorRegistry.run` and by the rate-limit dependency; a scrape-time collector reads review-queue depth and shadow agreement from the database. `logs.py` writes one structlog JSON line per HTTP request. One Alembic migration adds `usage_daily`, `rate_limit_buckets` and `metrics_history`. `ratelimit.py` gains `PostgresTokenBucketLimiter` (row lock per key). `services/usage.py` materialises `usage_daily` (CLI + nightly GitHub Actions job) and `/v1/usage` reads it, computing only days after the last materialised day live. `detector_server.py` is a tiny FastAPI app that serves any locally loaded image detector over HTTP; `detectors/http.py` (`HttpDetector`) calls it when `IMAGE_DETECTOR_URL` is set. `infra/` gains `Dockerfile.image`-based `image-detector`, a second API replica, Prometheus and Grafana (compose profiles), dashboard JSON and alert rules; a CI job brings the whole stack up and proves the shared rate limit, the HTTP image path, scraping and Grafana provisioning. `ml/moderation_ml/eval/drift.py` samples, scores and records drift.

**Tech Stack:** Python 3.12, FastAPI, SQLAlchemy 2, Alembic, prometheus-client, prometheus-fastapi-instrumentator, structlog, httpx, pytest; Docker Compose, Prometheus, Grafana (file provisioning), GitHub Actions; scikit-learn (drift macro-F1); k6.

## Global Constraints

- Exit criteria (spec 14, verbatim):
  - "`/metrics`, Grafana dashboard, alerts configured; drift monitor has ≥ 4 weekly samples plotted."
  - "Image detector in its own container via `HttpDetector`; `RATE_LIMIT_BACKEND=postgres` works with 2 API replicas."
  - "GPU deployment of the image detector demonstrated once (can be torn down after)."
  - "`usage_daily` materialised nightly; `/v1/usage` reads it."
- Metrics (spec 11, verbatim): "`prometheus-fastapi-instrumentator` exposes `/metrics`: request count, latency histogram by endpoint, in-flight; custom counters `moderation_label_total{endpoint,label}`, `detector_latency_seconds{detector}`, `detector_errors_total`, `rate_limited_total`, `review_items_created_total`."
- Dashboard (spec 11, verbatim): "Grafana dashboard `infra/grafana/moderation.json`: RPS, p50/p95/p99 by endpoint, error rate, label distribution over time, review queue depth, shadow agreement."
- Alerts (spec 11, verbatim): "p95 text latency > 500 ms for 10 min; error rate > 2%; label distribution drift — share of `neutral` moves > 15 points vs 7-day mean (proxy for data drift)."
- Drift (spec 11, verbatim): "Drift monitor job (`ml/eval/drift.py`, weekly, manual trigger acceptable): sample 100 recent requests with stored input, export for relabelling, compute F1 against the active model, append to `metrics_history` table; plotted on `/evaluation`." (`/evaluation` is a Phase 7 console page; in Phase 6 the series is plotted in Grafana.)
- Logs (spec 11, verbatim): "Structured JSON logs (`structlog`), one line per request with `request_id`, key prefix, endpoint, label, latency; never raw text at `INFO`."
- Compose (spec 11): `image-detector` built from `apps/api/Dockerfile.image`, port 8001, "`HttpDetector` target"; `prometheus` (`prom/prometheus`, 9090); `grafana` (`grafana/grafana`, 3001; dashboards in `infra/grafana/`).
- `RATE_LIMIT_BACKEND` is `memory` (default) or `postgres`. `IMAGE_DETECTOR_URL` set ⇒ the image detector is an `HttpDetector` (spec 11 env table). Timeouts: `IMAGE_DETECTOR_TIMEOUT_S` 15.
- `usage_daily(api_key_id, date, endpoint, label, count)`, PK `(api_key_id, date, endpoint, label)`, "materialised by a nightly job; also computable on the fly" (spec 03).
- `/v1/usage` response shape is unchanged (spec 02). `/metrics` is unauthenticated (spec 02 operational endpoints). Every moderation response still carries `model_version`.
- Free-tier hosting: API on a Hugging Face Docker Space (2 vCPU, CPU only); Postgres on Supabase via the session pooler (about 15 connections in total); RLS enabled on every public table (new tables get RLS + `anon`/`authenticated` revoked in the migration, as Phase 3 does); console on Vercel.
- `moderation_api.detectors.*`, `moderation_api.normalize` and `moderation_api.db.*` must not import `prometheus_client`, `prometheus_fastapi_instrumentator` or `structlog` at module level: `ml/` installs the API package with `--no-deps` and imports those modules. (`registry.py` imports `observability` inside `run()`.)
- Tests run offline: SQLite in memory (`make test`), stub detectors only, no network, no Docker, no model weights. CI repeats the API tests on Postgres 16 (`TEST_DATABASE_URL`); SQL must be portable. Coverage gate ≥ 85 % stays.
- Never commit `.env`, datasets, drift samples (`data/drift/`), model weights or raw comments. Check `git status` before every commit.
- Spec changes are marked `<!-- added during Phase 6 -->` (or `<!-- changed during Phase 6 -->`) and land in the task that implements them. Ambiguities get a one-line `# DECISION:` comment.
- Do not invent numbers or URLs. Unknown values are written as **pending**. Host names in docs use the placeholders already used in `docs/deploy.md` (`<owner>-<space-name>.hf.space`).
- Shell: Windows Git Bash from the repo root unless a step says otherwise; quote paths; virtualenvs are `apps/api/.venv` and `ml/.venv` (`.venv/Scripts/python`).
- Definition of done per task: tests pass (`make test` for the API, `make ml-test` for ml), `make lint` passes (run `make fmt` first), plan checkbox ticked, commit made.

## Ordering and branch

Phases run in order (spec 14). Phase 6 starts after Phases 2, 3 and 4 are merged to `main`. Work on a branch `phase6-ops` created from `main` by the owner. Before Task 1, check the preconditions and stop (report to the owner) if one fails:

```bash
git log --oneline -1 main
test -f apps/api/moderation_api/services/governance.py   # Phase 3: shadow_agreement(db, version)
grep -n "class ShadowPrediction" apps/api/moderation_api/db/models.py   # Phase 3
grep -n "THREAD_DETECTOR\|thread_detector" apps/api/moderation_api/settings.py   # Phase 4
cd apps/api && .venv/Scripts/alembic heads   # note the single head; Task 5 revises it
```

Phase 6 uses earlier phases only through these interfaces: `record_request(...)` (adds `RequestRecord`/`ReviewItem` rows; counted by mapper listeners, not by editing it), `DetectorRegistry.run/explain/health`, `services.governance.shadow_agreement(db, version) -> tuple[int, float | None]`, and the `review_items.status` / `model_versions.status` values from spec 03. If Phase 3 or 4 changed a function this plan edits (`DetectorRegistry.load_all`, `require_api_key`, `create_app`, `routers/usage.py`), keep their lines and add only the lines this plan marks as new.

## Owner-only steps

Tasks 1–16 run offline and can be done by agents overnight (Task 14's CI job runs on GitHub after push). These steps cannot:

| step | what the owner does | why an agent cannot |
| --- | --- | --- |
| 17.1 | Merge Phase 6 to `main` so the Space redeploys and runs the migration; check the Supabase advisor shows `usage_daily`, `rate_limit_buckets`, `metrics_history` as "RLS enabled, no policy" | GitHub/HF/Supabase accounts |
| 17.2 | Set the Space's `DB_POOL_SIZE`/`DB_MAX_OVERFLOW` per `docs/deploy.md` and `RATE_LIMIT_BACKEND=postgres` | Space settings |
| 17.3 | Create the image-detector Space, set variable `HF_IMAGE_SPACE`, secrets `DETECTOR_SHARED_TOKEN` on both Spaces, then `IMAGE_DETECTOR_URL` on the API Space | HF and GitHub accounts |
| 17.4 | Run `.github/workflows/usage-rollup.yml` once by hand (uses the `DATABASE_URL` secret added in Phase 3) and check `/v1/usage` | GitHub account |
| 17.5 | Monitoring: run the `obs` compose profile (or a hosted Grafana) against the Space, import the dashboard and alert rules, add a contact point | hosted accounts; choice of host |
| 17.6 | GPU demo: build `Dockerfile.image` with a CUDA wheel index, run it on a GPU host with `IMAGE_DEVICE=cuda`, point a test API at it, run `infra/k6/image.js`, commit the summary, tear down | GPU host (may be paid) |
| 17.7 | Drift: every week for ≥ 4 weeks run `drift.py sample`, relabel 100 rows blind, run `drift.py record`; check the Grafana drift panel | 4 weeks of real time; human labels; production data |

Production request volume is unknown, so whether 100 text requests with stored input exist in each 7-day window is unknown; `drift.py sample` reports how many it found.

## Decisions taken in this plan (spec changes land in the task that implements them)

1. **Two registries.** Custom counters are process-wide module globals (created once). HTTP metrics and the scrape-time gauges use a registry per app, so tests can create many apps without duplicate-timeseries errors. `/metrics` serves both (Task 1, spec 02 note).
2. **Counting by mapper events.** `moderation_label_total{endpoint,label}` and `review_items_created_total{reason}` increment in SQLAlchemy `after_insert` listeners on `RequestRecord` and `ReviewItem`. Every endpoint (text, image, thread) and every review path (policy, sampling, Phase 3 feedback) is counted without router edits. A rolled-back insert can over-count by one; acceptable for monitoring (Task 2).
3. **Label sets.** `detector_errors_total{detector}`, `review_items_created_total{reason}`, `rate_limited_total` (no labels). `InvalidImage` (the client's corrupt file) is not a detector error (Task 2, spec 11 note).
4. **Access log.** One JSON line per HTTP request except `/health` and `/metrics`: `event="request"`, `request_id`, `method`, `path`, `status`, `latency_ms`, and when known `key_prefix`, `endpoint`, `label`. Uvicorn's own access log is turned off in the Dockerfiles (Task 3).
5. **Review queue depth** = review items with `status = 'pending'` (first decisions waiting). Second reviews are not counted. Shadow gauges: `shadow_agreement_ratio{model_version}` and `shadow_predictions_count{model_version}` from Phase 3's `shadow_agreement`, cached 30 s per process (Task 4).
6. **Postgres rate limiter.** Table `rate_limit_buckets(key_id PK, tokens, updated_s, created_at)`. One short transaction per request: `INSERT … ON CONFLICT DO NOTHING` for a new key, `SELECT … FOR UPDATE`, refill by wall-clock seconds, take a token. The same SQL runs on SQLite in tests. If the database is down the request fails (the request log needs the database anyway); no in-memory fallback (Task 6).
7. **Connection budget for 2 replicas.** Each replica uses `DB_POOL_SIZE=4`, `DB_MAX_OVERFLOW=2` (at most 12 connections for two replicas, leaving about 3 of Supabase's ~15 for jobs, CLI and Grafana). These are configuration choices, not measurements; the owner checks the Supabase connection graph (Task 16 docs, 17.2).
8. **`usage_daily` watermark.** Days up to the latest `usage_daily.date` are read from the table; later days (normally today) are computed from `requests`. The nightly job materialises every day after the watermark up to yesterday (UTC), so a missed night catches up. No extra bookkeeping table (Tasks 7–8, spec 02/03 notes).
9. **`metrics_history`** is a new table (spec 03 gap): `id (mh_…), detector, model_version, metric, value, n, sample_date, detail jsonb, created_at`, unique `(detector, metric, model_version, sample_date)` (Task 5).
10. **HttpDetector.** `IMAGE_DETECTOR_URL` wins over `IMAGE_DETECTOR`. `load()` does not fail when the remote is down (the API keeps serving text); `/health` reports `"image": "error"` and image requests get `503 detector_unavailable`. Health is cached 10 s. `version` comes from the remote's `/health` and is refreshed from each response. Remote `415` → `InvalidImage` (→ API 415). Calls carry `Authorization: Bearer <DETECTOR_SHARED_TOKEN>` when set; the detector server requires it when set (a public Space must not bypass API keys and rate limits) (Tasks 9–10, spec 04/07/11 notes).
11. **Wire format.** JSON: `POST /v1/predict` body `{image_base64, caption, language, text, normalized_text}` → `DetectorOutput`; `POST /v1/explain` body `{input, output}` → `Explanation`; `GET /health` → `{status, detector, version, device}`. Deferred explanations keep working because `HttpDetector.explain()` calls `/v1/explain` (Task 9).
12. **GPU.** New setting `IMAGE_DEVICE` (`cpu` default, `cuda`). `Dockerfile.image` takes `ARG TORCH_INDEX` (default the CPU wheel index already used in the repo); the owner passes the CUDA wheel index that matches the GPU host's driver. `load()` raises if `cuda` is requested and unavailable (Task 11).
13. **Compose profiles.** `image` (image-detector), `replicas` (`api-b` on port 8002), `obs` (prometheus, grafana). Plain `docker compose up` still starts only db, api, console, so the existing CI `docker` job is unchanged (Task 12).
14. **Alert details the spec leaves open.** Error rate = share of `5xx` responses over 5 min, `for: 5m`. Drift = `|neutral share over 1 h − neutral share over 7 d| > 0.15`, `for: 30m` (the 7-day mean is the count-weighted share). No-data = OK (no traffic is not an alert). Contact points are owner-only (Task 13, spec 11 note).
15. **Drift.** Text endpoint only (image inputs are not stored). Sample = up to 100 text requests with stored input from the last 7 days served by the `active` text version, seeded by the sample date. The annotator file has no model label (blind relabel); `record` computes macro-F1 of the served label against the gold label with `evaluate._block` (same definition as offline metrics), rows labelled `skip` are dropped. Plotted in Grafana through a Postgres datasource; the hosted reader role needs an RLS `SELECT` policy on `metrics_history` (Tasks 13, 15, 16).
16. **Two replicas are proven in CI** (`ops` job: both replicas behind the Postgres limiter, one key limited to 5/min, 10 alternating requests → 5 (or 6 with one refill) succeed and both replicas return 429). Hosting two Spaces is optional (Task 14).

---

## File structure

```
apps/api/
  moderation_api/observability.py        PROCESS_REGISTRY, counters/histogram, setup_metrics, mapper listeners, GovernanceCollector
  moderation_api/logs.py                 configure_logging, log_fields, AccessLogMiddleware
  moderation_api/ratelimit.py            PostgresTokenBucketLimiter, build_limiter, rate_limited_total (modify)
  moderation_api/services/usage.py       usage_rows, materialise_day, pending_days, rollup
  moderation_api/routers/usage.py        reads usage_daily + live tail (modify)
  moderation_api/detectors/wire.py       WireInput, encode_input, decode_input
  moderation_api/detectors/http.py       HttpDetector, _make_client
  moderation_api/detectors/registry.py   DetectorUnavailable, IMAGE_DETECTOR_URL, device, run() metrics (modify)
  moderation_api/detectors/image_clip.py device (modify)
  moderation_api/detector_server.py      create_detector_app, app
  moderation_api/db/models.py            UsageDaily, RateLimitBucket, MetricsHistory (modify)
  moderation_api/db/migrations/versions/e7b9d3a5c1f2_phase6_ops.py
  moderation_api/errors.py, main.py, auth.py, settings.py, cli.py (modify)
  Dockerfile (modify: --no-access-log), Dockerfile.image, pyproject.toml, .env.example (modify)
  tests/helpers_ops.py test_metrics.py test_metric_counters.py test_access_log.py test_governance_gauges.py
  tests/test_ratelimit_postgres.py test_usage_rollup.py test_usage.py (modify) test_detector_server.py
  tests/test_http_detector.py test_image_device.py test_infra_files.py test_ops_smoke.py test_migrations.py (modify)
infra/
  docker-compose.yml (modify), docker-compose.ci.yml
  prometheus/prometheus.yml
  grafana/moderation.json, grafana/provisioning/{datasources,dashboards,alerting}/*.yml
  scripts/ops_smoke.py
  hf-space-image/README.md
ml/
  moderation_ml/eval/drift.py, tests/test_drift.py
.github/workflows/ci.yml (modify: ops job), deploy-api.yml (modify: image-space job), usage-rollup.yml
docs/deploy.md, docs/phase-reports/phase6.md, Makefile, specs 02/03/04/07/11/14 (notes)
```

---

## Track A — Observability in the API

### Task 1: `/metrics` endpoint and metric definitions

**Files:**
- Create: `apps/api/moderation_api/observability.py`, `apps/api/tests/test_metrics.py`
- Modify: `apps/api/pyproject.toml`, `apps/api/moderation_api/main.py`, `docs/spec/02-api-contract.md`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Produces: `PROCESS_REGISTRY: CollectorRegistry`; `MODERATION_LABELS` (Counter `moderation_label_total`, labels `endpoint, label`); `DETECTOR_LATENCY` (Histogram `detector_latency_seconds`, label `detector`); `DETECTOR_ERRORS` (Counter `detector_errors_total`, label `detector`); `RATE_LIMITED` (Counter `rate_limited_total`); `REVIEW_ITEMS_CREATED` (Counter `review_items_created_total`, label `reason`); `LATENCY_BUCKETS: tuple[float, ...]`; `setup_metrics(app: FastAPI) -> CollectorRegistry` (also stores it as `app.state.metrics_registry` and adds `GET /metrics`).

- [ ] **Step 1: Write the failing test**

`apps/api/tests/test_metrics.py`:

```python
from moderation_api.main import create_app


def _types(body: str) -> dict[str, str]:
    out = {}
    for line in body.splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split(" ", 3)
            out[name] = kind
    return out


def test_metrics_endpoint_exposes_http_and_custom_metrics(client, auth):
    client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth)
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    types = _types(r.text)
    assert types["http_requests_total"] == "counter"
    assert types["http_request_duration_seconds"] == "histogram"
    assert types["http_requests_inprogress"] == "gauge"
    assert types["moderation_label_total"] == "counter"
    assert types["detector_latency_seconds"] == "histogram"
    assert types["detector_errors_total"] == "counter"
    assert types["rate_limited_total"] == "counter"
    assert types["review_items_created_total"] == "counter"
    assert 'handler="/v1/moderate/text"' in r.text


def test_metrics_needs_no_auth_and_skips_itself(client):
    client.get("/metrics")
    body = client.get("/metrics").text
    assert 'handler="/metrics"' not in body
    assert 'handler="/health"' not in body


def test_two_apps_in_one_process(settings):
    # Tests and uvicorn reloads build several apps; metric registration must not collide.
    create_app(settings)
    create_app(settings)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_metrics.py -q`
Expected: FAIL — `/metrics` returns 404.

- [ ] **Step 3: Add the dependencies and check the library signature**

In `apps/api/pyproject.toml` `dependencies`, after `"huggingface-hub>=0.24",` add:

```toml
  "prometheus-client>=0.20",
  "prometheus-fastapi-instrumentator>=7.0",
```

Run: `cd apps/api && .venv/Scripts/pip install -e ".[dev]" && .venv/Scripts/python -c "import inspect, prometheus_fastapi_instrumentator as p; print(inspect.signature(p.Instrumentator)); print(inspect.signature(p.metrics.default))"`
Expected: both signatures list a `registry` parameter, and `metrics.default` lists `latency_lowr_buckets`. If either is missing, the installed version is too old: raise the pin to the version that has them and re-run.

- [ ] **Step 4: Write the module**

`apps/api/moderation_api/observability.py`:

```python
"""Prometheus metrics (spec 11).

HTTP metrics (request count, latency histogram by endpoint, in-flight) come from
prometheus-fastapi-instrumentator and live in a registry per app. The moderation counters are
module globals in one process-wide registry. /metrics serves both.
"""

from fastapi import FastAPI, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from prometheus_fastapi_instrumentator import Instrumentator, metrics

# DECISION: counters are created once per process (module globals); the HTTP metrics get a fresh
# registry per app so tests can build many apps without "Duplicated timeseries" errors.
PROCESS_REGISTRY = CollectorRegistry()

# Seconds. Covers the text target (300 ms), the text alert (500 ms), image p95 (2 s) and the
# image timeout (15 s).
LATENCY_BUCKETS = (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0, 10.0, 15.0)

MODERATION_LABELS = Counter(
    "moderation_label_total",
    "Moderation decisions logged, by endpoint and label",
    ["endpoint", "label"],
    registry=PROCESS_REGISTRY,
)
DETECTOR_LATENCY = Histogram(
    "detector_latency_seconds",
    "Time spent in a detector call (including HTTP for remote detectors)",
    ["detector"],
    buckets=LATENCY_BUCKETS,
    registry=PROCESS_REGISTRY,
)
DETECTOR_ERRORS = Counter(
    "detector_errors_total",
    "Detector calls that raised or timed out",
    ["detector"],
    registry=PROCESS_REGISTRY,
)
RATE_LIMITED = Counter(
    "rate_limited_total", "Requests rejected with 429 rate_limited", registry=PROCESS_REGISTRY
)
REVIEW_ITEMS_CREATED = Counter(
    "review_items_created_total",
    "Review items created, by reason",
    ["reason"],
    registry=PROCESS_REGISTRY,
)


def setup_metrics(app: FastAPI) -> CollectorRegistry:
    registry = CollectorRegistry()
    inst = Instrumentator(
        should_group_status_codes=True,
        should_ignore_untemplated=True,
        should_instrument_requests_inprogress=True,
        inprogress_labels=True,
        excluded_handlers=["/metrics", "/health"],
        registry=registry,
    )
    inst.add(metrics.default(latency_lowr_buckets=LATENCY_BUCKETS, registry=registry))
    inst.instrument(app)
    app.state.metrics_registry = registry

    @app.get("/metrics", include_in_schema=False)
    def metrics_endpoint() -> Response:
        body = generate_latest(registry) + generate_latest(PROCESS_REGISTRY)
        return Response(body, media_type=CONTENT_TYPE_LATEST)

    return registry
```

In `apps/api/moderation_api/main.py` add `from moderation_api.observability import setup_metrics` to the imports, and directly after `app.state.session_factory = make_session_factory(engine)` add:

```python
    setup_metrics(app)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_metrics.py -q`
Expected: PASS (3 tests). Then `make test` — PASS.

- [ ] **Step 6: Spec notes**

In `docs/spec/02-api-contract.md`, replace the line ``- `GET /metrics` → Prometheus text format (Phase 6).`` with:

```markdown
- `GET /metrics` → Prometheus text format (Phase 6). <!-- added during Phase 6 --> HTTP metrics `http_requests_total{handler,method,status}` (status grouped as `2xx`/`4xx`/`5xx`), `http_request_duration_seconds{handler,method}` (histogram), `http_requests_inprogress{handler,method}`, plus the moderation counters listed in `11-infra-devops-observability.md`. `/metrics` and `/health` are not themselves counted. Each API replica exposes its own counters; Prometheus sums them.
```

In `docs/spec/11-infra-devops-observability.md`, under the `prometheus-fastapi-instrumentator` bullet add:

```markdown
  <!-- added during Phase 6 --> Code: `apps/api/moderation_api/observability.py`. Latency buckets (seconds): 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 5, 10, 15 for both HTTP and detector histograms.
```

- [ ] **Step 7: Lint and commit**

```bash
make fmt && make lint
git add apps/api/pyproject.toml apps/api/moderation_api/observability.py apps/api/moderation_api/main.py apps/api/tests/test_metrics.py docs/spec/02-api-contract.md docs/spec/11-infra-devops-observability.md
git commit -m "feat(api): Prometheus /metrics with HTTP and moderation metric definitions"
```

### Task 2: Feed the moderation counters

**Files:**
- Create: `apps/api/tests/helpers_ops.py`, `apps/api/tests/test_metric_counters.py`
- Modify: `apps/api/moderation_api/observability.py`, `apps/api/moderation_api/detectors/registry.py`, `apps/api/moderation_api/ratelimit.py`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Consumes: Task 1 counters.
- Produces: SQLAlchemy listeners `_count_request` (on `RequestRecord` `after_insert`) and `_count_review_item` (on `ReviewItem` `after_insert`) in `observability.py`; `DetectorRegistry.run` observes `detector_latency_seconds{detector}` and increments `detector_errors_total{detector}`; `rate_limit` increments `rate_limited_total`. Test helpers `sample(name: str, labels: dict | None = None) -> float` and `ops_request(rid: str, *, label="hate", endpoint="text", created_at=None, api_key_id="key_test", model_version="text-stub-0.0.1", input_text="some text") -> RequestRecord` (not added to a session).

- [ ] **Step 1: Write the test helpers and the failing tests**

`apps/api/tests/helpers_ops.py`:

```python
from datetime import datetime

from moderation_api.db.models import RequestRecord
from moderation_api.observability import PROCESS_REGISTRY


def sample(name: str, labels: dict | None = None) -> float:
    return PROCESS_REGISTRY.get_sample_value(name, labels or {}) or 0.0


def ops_request(
    rid: str,
    *,
    label: str = "hate",
    endpoint: str = "text",
    created_at: datetime | None = None,
    api_key_id: str = "key_test",
    model_version: str = "text-stub-0.0.1",
    input_text: str | None = "some text",
) -> RequestRecord:
    row = RequestRecord(
        id=rid,
        api_key_id=api_key_id,
        endpoint=endpoint,
        model_version=model_version,
        language_requested="auto",
        language_detected="en",
        label=label,
        scores={"hate": 0.9, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1},
        confidence=0.9,
        target_groups=[],
        policy_category="hate_speech",
        severity="high",
        recommended_action="remove",
        needs_review=False,
        explanation={"method": "none"},
        input_hash="h",
        input_text=input_text,
        latency_ms=5,
    )
    if created_at is not None:
        row.created_at = created_at
    return row
```

`apps/api/tests/test_metric_counters.py`:

```python
import pytest

from moderation_api.db.models import ApiKey, ReviewItem
from moderation_api.detectors.base import DetectorInput
from tests.helpers_ops import sample

REASONS = ("low_confidence", "severe", "feedback", "sampled")


def test_label_counter_counts_logged_requests(client, auth):
    before = sample("moderation_label_total", {"endpoint": "text", "label": "hate"})
    r = client.post("/v1/moderate/text", json={"text": "you stubhate"}, headers=auth)
    assert r.status_code == 200
    assert sample("moderation_label_total", {"endpoint": "text", "label": "hate"}) == before + 1


def test_review_counter_matches_rows(client, auth, db):
    before = sum(sample("review_items_created_total", {"reason": r}) for r in REASONS)
    rows_before = db.query(ReviewItem).count()
    client.post("/v1/moderate/text", json={"text": "you stubhate"}, headers=auth)
    client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth)
    created = db.query(ReviewItem).count() - rows_before
    after = sum(sample("review_items_created_total", {"reason": r}) for r in REASONS)
    assert after - before == created


def test_detector_latency_and_errors(app):
    reg = app.state.registry
    n0 = sample("detector_latency_seconds_count", {"detector": "text"})
    reg.run("text", DetectorInput(text="hi", normalized_text="hi"), 5.0)
    assert sample("detector_latency_seconds_count", {"detector": "text"}) == n0 + 1

    class Boom:
        name, version = "text", "boom"

        def predict(self, inp):
            raise RuntimeError("boom")

    reg._detectors["text"] = Boom()
    e0 = sample("detector_errors_total", {"detector": "text"})
    with pytest.raises(RuntimeError):
        reg.run("text", DetectorInput(text="hi", normalized_text="hi"), 5.0)
    assert sample("detector_errors_total", {"detector": "text"}) == e0 + 1


def test_rate_limited_counter(client, auth, db):
    db.query(ApiKey).one().rate_limit_per_min = 1
    db.commit()
    before = sample("rate_limited_total")
    client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
    r = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
    assert r.status_code == 429
    assert sample("rate_limited_total") == before + 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_metric_counters.py -q`
Expected: FAIL — counters stay at their previous values (deltas are 0).

- [ ] **Step 3: Implement**

Append to `apps/api/moderation_api/observability.py` (add `from sqlalchemy import event` and `from moderation_api.db.models import RequestRecord, ReviewItem` to the imports):

```python
# DECISION: count at insert time so every endpoint (text, image, thread) and every review path
# (policy, sampling, feedback) is covered without router edits. A rolled-back insert can
# over-count by one, which is fine for monitoring.
@event.listens_for(RequestRecord, "after_insert")
def _count_request(mapper, connection, target) -> None:
    MODERATION_LABELS.labels(target.endpoint, target.label).inc()


@event.listens_for(ReviewItem, "after_insert")
def _count_review_item(mapper, connection, target) -> None:
    REVIEW_ITEMS_CREATED.labels(target.reason).inc()
```

In `apps/api/moderation_api/detectors/registry.py` add `from time import perf_counter` and `from moderation_api.detectors.image_utils import InvalidImage` to the imports and replace `run` with:

```python
    def run(self, name: str, inp: DetectorInput, timeout_s: float) -> DetectorOutput:
        # Imported here: ml installs this package without its dependencies and imports detectors.
        from moderation_api.observability import DETECTOR_ERRORS, DETECTOR_LATENCY

        t0 = perf_counter()
        try:
            out = run_with_timeout(self.get(name), inp, timeout_s, pool=self._pool)
            self.validate_output(out)
            return out
        except InvalidImage:
            raise  # the client's file, not a detector failure
        except Exception:
            DETECTOR_ERRORS.labels(name).inc()
            raise
        finally:
            DETECTOR_LATENCY.labels(name).observe(perf_counter() - t0)
```

In `apps/api/moderation_api/ratelimit.py`, inside `rate_limit`, as the first line of the `if not allowed:` block add:

```python
        from moderation_api.observability import RATE_LIMITED

        RATE_LIMITED.inc()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_metric_counters.py tests/test_detectors.py tests/test_ratelimit.py -q`
Expected: PASS. Then `make test` — PASS. Also check ml still imports the detectors without prometheus: `cd ml && .venv/Scripts/python -c "import moderation_api.detectors.registry"` — no error.

- [ ] **Step 5: Spec note**

In `docs/spec/11-infra-devops-observability.md`, under the metrics bullet add:

```markdown
  <!-- added during Phase 6 --> Labels: `detector_errors_total{detector}`, `review_items_created_total{reason}`, `rate_limited_total` (none). `moderation_label_total` and `review_items_created_total` are incremented when a `requests` / `review_items` row is inserted, so every endpoint and review path is counted. A corrupt image (415) is not a detector error.
```

- [ ] **Step 6: Commit**

```bash
make fmt && make lint
git add apps/api/moderation_api/observability.py apps/api/moderation_api/detectors/registry.py apps/api/moderation_api/ratelimit.py apps/api/tests/helpers_ops.py apps/api/tests/test_metric_counters.py docs/spec/11-infra-devops-observability.md
git commit -m "feat(api): count labels, review items, detector latency/errors and 429s"
```

### Task 3: Structured JSON request logs

**Files:**
- Create: `apps/api/moderation_api/logs.py`, `apps/api/tests/test_access_log.py`
- Modify: `apps/api/pyproject.toml`, `apps/api/moderation_api/main.py`, `apps/api/moderation_api/auth.py`, `apps/api/moderation_api/observability.py`, `apps/api/Dockerfile`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Produces: `configure_logging(level: str = "INFO", stream: TextIO | None = None) -> None`; `log_fields() -> dict` (the current request's mutable log fields; a throwaway dict outside a request); `AccessLogMiddleware`; `SKIP_PATHS = ("/health", "/metrics")`.

- [ ] **Step 1: Write the failing test**

`apps/api/tests/test_access_log.py`:

```python
import io
import json

import pytest

from moderation_api.logs import configure_logging


@pytest.fixture
def logbuf(app):
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)
    yield buf
    configure_logging("INFO")


def _lines(buf):
    return [json.loads(x) for x in buf.getvalue().splitlines() if x.strip()]


def test_one_json_line_per_moderation_request(client, auth, logbuf):
    r = client.post("/v1/moderate/text", json={"text": "secret words stubhate"}, headers=auth)
    (line,) = [x for x in _lines(logbuf) if x.get("event") == "request"]
    assert line["request_id"] == r.headers["X-Request-Id"]
    assert line["method"] == "POST" and line["path"] == "/v1/moderate/text"
    assert line["status"] == 200 and isinstance(line["latency_ms"], int)
    assert line["key_prefix"] == auth["Authorization"].removeprefix("Bearer ")[:11]
    assert line["endpoint"] == "text" and line["label"] == "hate"
    assert line["level"] == "info"
    assert "secret words" not in logbuf.getvalue()


def test_unauthorised_request_logged_without_key(client, logbuf):
    client.post("/v1/moderate/text", json={"text": "x"})
    (line,) = [x for x in _lines(logbuf) if x.get("event") == "request"]
    assert line["status"] == 401 and "key_prefix" not in line


def test_health_and_metrics_not_logged(client, logbuf):
    client.get("/health")
    client.get("/metrics")
    assert [x for x in _lines(logbuf) if x.get("event") == "request"] == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_access_log.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'moderation_api.logs'`.

- [ ] **Step 3: Implement**

In `apps/api/pyproject.toml` `dependencies` add `"structlog>=24.1",` and run `cd apps/api && .venv/Scripts/pip install -e ".[dev]"`.

`apps/api/moderation_api/logs.py`:

```python
"""One structured JSON log line per HTTP request (spec 11). Never logs request text."""

import contextvars
import logging
import sys
from time import perf_counter
from typing import TextIO

import structlog
from starlette.middleware.base import BaseHTTPMiddleware

SKIP_PATHS = ("/health", "/metrics")

# A mutable dict per request. Handlers run in a worker thread with a copy of this context, so
# they add fields by mutating the dict (the copy points at the same object).
_fields: contextvars.ContextVar[dict | None] = contextvars.ContextVar("log_fields", default=None)


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> None:
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelName(level.upper())
        ),
        logger_factory=structlog.PrintLoggerFactory(stream or sys.stdout),
        cache_logger_on_first_use=False,
    )


def log_fields() -> dict:
    fields = _fields.get()
    return fields if fields is not None else {}


class AccessLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.url.path in SKIP_PATHS:
            return await call_next(request)
        fields: dict = {}
        token = _fields.set(fields)
        t0 = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            _fields.reset(token)
            structlog.get_logger("access").info(
                "request",
                request_id=getattr(request.state, "request_id", None),
                method=request.method,
                path=request.url.path,
                status=status,
                latency_ms=int((perf_counter() - t0) * 1000),
                **fields,
            )
```

In `apps/api/moderation_api/main.py` add `from moderation_api.logs import AccessLogMiddleware, configure_logging`. As the first line of `create_app` after `settings = settings or get_settings()` add `configure_logging(settings.log_level)`, and directly after `app.add_middleware(RequestIdMiddleware)` add `app.add_middleware(AccessLogMiddleware)`.

In `apps/api/moderation_api/auth.py` add `from moderation_api.logs import log_fields` and in `require_api_key` replace `return hit[1]` with `return _seen(hit[1])` and the final `return ctx` with `return _seen(ctx)`; add above `require_api_key`:

```python
def _seen(ctx: ApiKeyContext) -> ApiKeyContext:
    log_fields()["key_prefix"] = ctx.prefix
    return ctx
```

In `apps/api/moderation_api/observability.py` add `from moderation_api.logs import log_fields` and extend `_count_request`:

```python
@event.listens_for(RequestRecord, "after_insert")
def _count_request(mapper, connection, target) -> None:
    MODERATION_LABELS.labels(target.endpoint, target.label).inc()
    log_fields().update(endpoint=target.endpoint, label=target.label)
```

In `apps/api/Dockerfile`, in the `CMD` line replace `uvicorn moderation_api.main:app --host 0.0.0.0 --port 8000` with `uvicorn moderation_api.main:app --host 0.0.0.0 --port 8000 --no-access-log` (our JSON line replaces uvicorn's access line).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_access_log.py tests/test_auth.py tests/test_moderate_text.py -q`
Expected: PASS. Then `make test` — PASS.

- [ ] **Step 5: Spec note**

In `docs/spec/11-infra-devops-observability.md`, under the structlog bullet add:

```markdown
  <!-- added during Phase 6 --> One line per HTTP request except `/health` and `/metrics`: `event="request"`, `level`, `timestamp`, `request_id`, `method`, `path`, `status`, `latency_ms`, and when known `key_prefix`, `endpoint`, `label` (`apps/api/moderation_api/logs.py`). Uvicorn's access log is off (`--no-access-log`).
```

- [ ] **Step 6: Commit**

```bash
make fmt && make lint
git add apps/api/pyproject.toml apps/api/moderation_api/logs.py apps/api/moderation_api/main.py apps/api/moderation_api/auth.py apps/api/moderation_api/observability.py apps/api/Dockerfile apps/api/tests/test_access_log.py docs/spec/11-infra-devops-observability.md
git commit -m "feat(api): structured JSON access log per request without request text"
```

### Task 4: Review-queue and shadow-agreement gauges

**Files:**
- Create: `apps/api/tests/test_governance_gauges.py`
- Modify: `apps/api/moderation_api/observability.py`, `apps/api/moderation_api/main.py`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Consumes: Phase 3 `moderation_api.services.governance.shadow_agreement(db, version) -> tuple[int, float | None]`; `ModelVersion.status`, `ReviewItem.status`.
- Produces: `GovernanceCollector(session_factory, ttl_s: float = 30.0, clock=time.monotonic)` (a `prometheus_client` collector yielding `review_queue_depth`, `shadow_agreement_ratio{model_version}`, `shadow_predictions_count{model_version}`), registered on `app.state.metrics_registry` in `create_app`.

- [ ] **Step 1: Write the failing test**

`apps/api/tests/test_governance_gauges.py`:

```python
from moderation_api.db.models import ModelVersion, ReviewItem
from moderation_api.observability import GovernanceCollector
from tests.helpers_ops import ops_request


def _families(collector):
    return {f.name: f for f in collector.collect()}


def test_queue_depth_and_shadow_agreement(app, db, api_key, monkeypatch):
    monkeypatch.setattr(
        "moderation_api.services.governance.shadow_agreement", lambda db, v: (1200, 0.91)
    )
    for i in range(3):
        db.add(ops_request(f"req_g{i}"))
    db.flush()
    db.add(ReviewItem(id="rev_1", request_id="req_g0", reason="severe"))
    db.add(ReviewItem(id="rev_2", request_id="req_g1", reason="sampled"))
    db.add(ReviewItem(id="rev_3", request_id="req_g2", reason="severe", status="agreed"))
    db.add(ModelVersion(id="mv_s", detector="text", version="text-shadow-1", artifact_uri="x", status="shadow"))
    db.commit()
    fams = _families(GovernanceCollector(app.state.session_factory, ttl_s=0))
    assert fams["review_queue_depth"].samples[0].value == 2
    (agree,) = fams["shadow_agreement_ratio"].samples
    assert agree.labels == {"model_version": "text-shadow-1"} and agree.value == 0.91
    assert fams["shadow_predictions_count"].samples[0].value == 1200


def test_values_are_cached(app, db, api_key):
    t = [0.0]
    c = GovernanceCollector(app.state.session_factory, ttl_s=30, clock=lambda: t[0])
    assert _families(c)["review_queue_depth"].samples[0].value == 0
    db.add(ops_request("req_c"))
    db.flush()
    db.add(ReviewItem(id="rev_c", request_id="req_c", reason="severe"))
    db.commit()
    t[0] = 10.0
    assert _families(c)["review_queue_depth"].samples[0].value == 0  # cached
    t[0] = 31.0
    assert _families(c)["review_queue_depth"].samples[0].value == 1


def test_database_error_does_not_break_scrape(app):
    def broken():
        raise RuntimeError("db down")

    fams = _families(GovernanceCollector(broken, ttl_s=0))
    assert fams["review_queue_depth"].samples == []


def test_gauges_on_metrics_endpoint(client):
    body = client.get("/metrics").text
    assert "# TYPE review_queue_depth gauge" in body
    assert "# TYPE shadow_agreement_ratio gauge" in body
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_governance_gauges.py -q`
Expected: FAIL — `ImportError: cannot import name 'GovernanceCollector'`.

- [ ] **Step 3: Implement**

Append to `apps/api/moderation_api/observability.py` (add `import logging`, `import time`, `from prometheus_client.core import GaugeMetricFamily`, `from prometheus_client.registry import Collector`, `from sqlalchemy import func` and `ModelVersion` to the models import):

```python
log = logging.getLogger(__name__)


def _gauge_families(depth=None, shadows=()):
    queue = GaugeMetricFamily("review_queue_depth", "Review items waiting for a first decision")
    if depth is not None:
        queue.add_metric([], depth)
    agree = GaugeMetricFamily(
        "shadow_agreement_ratio",
        "Share of shadow predictions agreeing with the live label",
        labels=["model_version"],
    )
    count = GaugeMetricFamily(
        "shadow_predictions_count", "Shadow predictions stored", labels=["model_version"]
    )
    for version, n, agreement in shadows:
        count.add_metric([version], n)
        if agreement is not None:
            agree.add_metric([version], agreement)
    return [queue, agree, count]


class GovernanceCollector(Collector):
    """Scrape-time gauges read from the database, cached so scrapes stay cheap."""

    def __init__(self, session_factory, ttl_s: float = 30.0, clock=time.monotonic) -> None:
        self._sf, self._ttl, self._clock = session_factory, ttl_s, clock
        self._cache: tuple[int, list] | None = None
        self._at: float | None = None

    def describe(self):
        # Lets the registry learn the names without querying the database at start-up.
        return _gauge_families()

    def _read(self) -> tuple[int, list]:
        from moderation_api.services import governance  # Phase 3

        with self._sf() as db:
            # DECISION: queue depth = first decisions waiting (status pending).
            depth = db.query(func.count(ReviewItem.id)).filter(ReviewItem.status == "pending")
            depth = depth.scalar() or 0
            versions = [
                v for (v,) in db.query(ModelVersion.version).filter(ModelVersion.status == "shadow")
            ]
            shadows = [(v, *governance.shadow_agreement(db, v)) for v in versions]
        return depth, shadows

    def collect(self):
        now = self._clock()
        if self._at is None or now - self._at >= self._ttl:
            try:
                self._cache = self._read()
            except Exception:
                log.exception("governance gauges: database read failed")
            self._at = now
        if self._cache is None:
            return _gauge_families()
        return _gauge_families(*self._cache)
```

In `apps/api/moderation_api/main.py` import `GovernanceCollector` next to `setup_metrics` and replace `setup_metrics(app)` with:

```python
    setup_metrics(app).register(GovernanceCollector(app.state.session_factory))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_governance_gauges.py tests/test_metrics.py -q`
Expected: PASS. Then `make test` — PASS.

- [ ] **Step 5: Spec note**

In `docs/spec/11-infra-devops-observability.md`, under the metrics bullet add:

```markdown
  <!-- added during Phase 6 --> Scrape-time gauges for the dashboard: `review_queue_depth` (review items with status `pending`), `shadow_agreement_ratio{model_version}` and `shadow_predictions_count{model_version}` for versions in `shadow` status; read from the database at most every 30 s per replica.
```

- [ ] **Step 6: Commit**

```bash
make fmt && make lint
git add apps/api/moderation_api/observability.py apps/api/moderation_api/main.py apps/api/tests/test_governance_gauges.py docs/spec/11-infra-devops-observability.md
git commit -m "feat(api): review queue depth and shadow agreement gauges"
```

---

## Track B — Data model and scale

### Task 5: Migration — `usage_daily`, `rate_limit_buckets`, `metrics_history`

**Files:**
- Create: `apps/api/moderation_api/db/migrations/versions/e7b9d3a5c1f2_phase6_ops.py`
- Modify: `apps/api/moderation_api/db/models.py`, `apps/api/tests/test_migrations.py`, `apps/api/tests/test_db_models.py`, `docs/spec/03-data-model.md`

**Interfaces:**
- Produces: ORM classes `UsageDaily(api_key_id, date, endpoint, label, count, created_at)` (composite PK), `RateLimitBucket(key_id, tokens, updated_s, created_at)`, `MetricsHistory(id, detector, model_version, metric, value, n, sample_date, detail, created_at)` with unique constraint `uq_metrics_history_sample`; Alembic revision `e7b9d3a5c1f2` whose `down_revision` is the head found in the precondition check (normally Phase 3's `c4d2e8f1a9b3`).

- [ ] **Step 1: Write the failing tests**

Append to `apps/api/tests/test_db_models.py`:

```python
def test_phase6_tables_roundtrip(db):
    from datetime import date

    from moderation_api.db.models import MetricsHistory, RateLimitBucket, UsageDaily

    db.add(UsageDaily(api_key_id="key_x", date=date(2026, 12, 9), endpoint="text", label="hate", count=3))
    db.add(RateLimitBucket(key_id="key_x", tokens=59.0, updated_s=1000.5))
    db.add(
        MetricsHistory(
            id="mh_1", detector="text", model_version="v1", metric="drift_macro_f1",
            value=0.71, n=100, sample_date=date(2026, 12, 9), detail={"accuracy": 0.8},
        )
    )
    db.commit()
    assert db.get(UsageDaily, ("key_x", date(2026, 12, 9), "text", "hate")).count == 3
    assert db.get(RateLimitBucket, "key_x").tokens == 59.0
    assert db.get(MetricsHistory, "mh_1").detail == {"accuracy": 0.8}
```

Append to `apps/api/tests/test_migrations.py` (it already imports `io` since Phase 3; add `from alembic.script import ScriptDirectory`):

```python
PHASE6 = "e7b9d3a5c1f2"
PHASE6_TABLES = {"usage_daily", "rate_limit_buckets", "metrics_history"}


def _previous(cfg) -> str:
    return ScriptDirectory.from_config(cfg).get_revision(PHASE6).down_revision


def test_phase6_upgrade_and_downgrade(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'p6.sqlite').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    cfg = Config(str(API_DIR / "alembic.ini"))
    try:
        command.upgrade(cfg, "head")
        insp = inspect(create_engine(url))
        assert PHASE6_TABLES <= set(insp.get_table_names())
        pk = insp.get_pk_constraint("usage_daily")["constrained_columns"]
        assert pk == ["api_key_id", "date", "endpoint", "label"]
        uniques = {u["name"] for u in insp.get_unique_constraints("metrics_history")}
        assert "uq_metrics_history_sample" in uniques
        command.downgrade(cfg, _previous(cfg))
        assert not PHASE6_TABLES & set(inspect(create_engine(url)).get_table_names())
    finally:
        get_settings.cache_clear()


def test_phase6_postgres_sql_locks_down_new_tables(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/x")
    get_settings.cache_clear()
    buf = io.StringIO()
    cfg = Config(str(API_DIR / "alembic.ini"), output_buffer=buf)
    try:
        command.upgrade(cfg, f"{_previous(cfg)}:{PHASE6}", sql=True)
    finally:
        get_settings.cache_clear()
    sql = buf.getvalue()
    for t in sorted(PHASE6_TABLES):
        assert f"ALTER TABLE public.{t} ENABLE ROW LEVEL SECURITY" in sql
    assert (
        "REVOKE ALL ON public.usage_daily, public.rate_limit_buckets, public.metrics_history "
        "FROM anon, authenticated" in sql
    )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_db_models.py tests/test_migrations.py -q`
Expected: FAIL — `ImportError: cannot import name 'MetricsHistory'` and alembic "Can't locate revision identified by 'e7b9d3a5c1f2'".

- [ ] **Step 3: Implement the models**

In `apps/api/moderation_api/db/models.py` add `Date` and `UniqueConstraint` to the `sqlalchemy` import list (keep it sorted) and `import datetime as dt` next to `from datetime import datetime`. Append:

```python
class UsageDaily(Base):
    """Per-key daily counts, materialised nightly from `requests` (spec 03)."""

    __tablename__ = "usage_daily"
    api_key_id: Mapped[str] = mapped_column(String, primary_key=True)
    date: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    endpoint: Mapped[str] = mapped_column(String, primary_key=True)
    label: Mapped[str] = mapped_column(String, primary_key=True)
    count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = _ts()


class RateLimitBucket(Base):
    """Token bucket per API key, shared by every replica (RATE_LIMIT_BACKEND=postgres)."""

    __tablename__ = "rate_limit_buckets"
    key_id: Mapped[str] = mapped_column(String, primary_key=True)
    tokens: Mapped[float] = mapped_column(Float)
    updated_s: Mapped[float] = mapped_column(Float)  # epoch seconds of the last refill
    created_at: Mapped[datetime] = _ts()


class MetricsHistory(Base):
    """Time series of model metrics, e.g. weekly drift macro-F1 (spec 11)."""

    __tablename__ = "metrics_history"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    detector: Mapped[str] = mapped_column(String)
    model_version: Mapped[str] = mapped_column(String)
    metric: Mapped[str] = mapped_column(String)
    value: Mapped[float] = mapped_column(Float)
    n: Mapped[int] = mapped_column(Integer)
    sample_date: Mapped[dt.date] = mapped_column(Date)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = _ts()

    __table_args__ = (
        UniqueConstraint(
            "detector", "metric", "model_version", "sample_date", name="uq_metrics_history_sample"
        ),
    )
```

(`dt.date`, not a bare `date`: in `date: Mapped[date] = …` Python assigns the column before it evaluates the annotation, so a bare `date` would refer to the column.)

- [ ] **Step 4: Write the migration**

First run `cd apps/api && .venv/Scripts/alembic heads` and use the printed revision as `down_revision` below (expected `c4d2e8f1a9b3`, Phase 3). If it differs, put the printed value in both the docstring and `down_revision`.

`apps/api/moderation_api/db/migrations/versions/e7b9d3a5c1f2_phase6_ops.py`:

```python
"""phase 6: usage_daily, rate_limit_buckets, metrics_history

Revision ID: e7b9d3a5c1f2
Revises: c4d2e8f1a9b3
Create Date: 2026-12-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e7b9d3a5c1f2"
# The head when Phase 6 started (Phase 3's governance migration); see the plan's preconditions.
down_revision: str | Sequence[str] | None = "c4d2e8f1a9b3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = ("usage_daily", "rate_limit_buckets", "metrics_history")


def _created_at() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    op.create_table(
        "usage_daily",
        sa.Column("api_key_id", sa.String(), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("endpoint", sa.String(), nullable=False),
        sa.Column("label", sa.String(), nullable=False),
        sa.Column("count", sa.Integer(), nullable=False),
        _created_at(),
        sa.PrimaryKeyConstraint("api_key_id", "date", "endpoint", "label"),
    )
    op.create_table(
        "rate_limit_buckets",
        sa.Column("key_id", sa.String(), nullable=False),
        sa.Column("tokens", sa.Float(), nullable=False),
        sa.Column("updated_s", sa.Float(), nullable=False),
        _created_at(),
        sa.PrimaryKeyConstraint("key_id"),
    )
    op.create_table(
        "metrics_history",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("detector", sa.String(), nullable=False),
        sa.Column("model_version", sa.String(), nullable=False),
        sa.Column("metric", sa.String(), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("n", sa.Integer(), nullable=False),
        sa.Column("sample_date", sa.Date(), nullable=False),
        sa.Column("detail", sa.JSON(), nullable=False),
        _created_at(),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "detector", "metric", "model_version", "sample_date", name="uq_metrics_history_sample"
        ),
    )
    if op.get_context().dialect.name == "postgresql":
        _lock_down_postgres()


def _lock_down_postgres() -> None:
    # Same pattern as Phase 3: RLS without policies plus revoking the Supabase API roles; the
    # API connects as the table owner. Plain Postgres has no anon role, hence the guard.
    for table in TABLES:
        op.execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY")
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') "
        "AND EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN "
        "REVOKE ALL ON public.usage_daily, public.rate_limit_buckets, public.metrics_history "
        "FROM anon, authenticated; "
        "END IF; END $$;"
    )


def downgrade() -> None:
    for table in reversed(TABLES):
        op.drop_table(table)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_db_models.py tests/test_migrations.py -q`
Expected: PASS. Then `make test` — PASS.

- [ ] **Step 6: Spec 03**

In `docs/spec/03-data-model.md`:
- In the first paragraph's prefix list add `mh_` and append `<!-- changed during Phase 6 -->`.
- Under the `usage_daily` table add: `<!-- added during Phase 6 --> Plus `created_at`. Materialised by `python -m moderation_api.cli rollup-usage` from `.github/workflows/usage-rollup.yml` every night (UTC): every day after the latest materialised `date` up to yesterday. Days are UTC calendar days of `requests.created_at`.`
- After `usage_daily` add:

```markdown
## rate_limit_buckets

<!-- added during Phase 6 -->

| column | type | notes |
| --- | --- | --- |
| key_id | text PK | API key id |
| tokens | real | tokens left after the last request |
| updated_s | double | epoch seconds of the last refill (wall clock of the replica) |

Used only when `RATE_LIMIT_BACKEND=postgres`; one row per key, locked per request so replicas share one bucket.

## metrics_history

<!-- added during Phase 6 -->

| column | type | notes |
| --- | --- | --- |
| id | text PK | `mh_` + ULID or UUID hex |
| detector | text | `text` |
| model_version | text | version that served the sampled requests |
| metric | text | `drift_macro_f1` |
| value | real | |
| n | integer | labelled rows used |
| sample_date | date | day the sample was drawn |
| detail | jsonb | accuracy, per-class and per-language scores |

Unique `(detector, metric, model_version, sample_date)`; re-recording a sample replaces its row.
```
- In `## Migrations` append: `<!-- added during Phase 6 --> The Phase 6 migration (`e7b9d3a5c1f2`) adds `usage_daily`, `rate_limit_buckets` and `metrics_history` with RLS enabled and `anon`/`authenticated` revoked on Postgres.`

- [ ] **Step 7: Commit**

```bash
make fmt && make lint
git add apps/api/moderation_api/db/models.py apps/api/moderation_api/db/migrations/versions/e7b9d3a5c1f2_phase6_ops.py apps/api/tests/test_db_models.py apps/api/tests/test_migrations.py docs/spec/03-data-model.md
git commit -m "feat(db): usage_daily, rate_limit_buckets and metrics_history tables"
```

### Task 6: Postgres token bucket shared by replicas

**Files:**
- Create: `apps/api/tests/test_ratelimit_postgres.py`
- Modify: `apps/api/moderation_api/ratelimit.py`, `apps/api/moderation_api/main.py`, `apps/api/moderation_api/cli.py`, `apps/api/tests/test_cli.py`, `docs/spec/02-api-contract.md`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Consumes: `RateLimitBucket` (Task 5).
- Produces: `PostgresTokenBucketLimiter(session_factory, clock: Callable[[], float] = time.time)` with `check(key_id: str, per_min: int) -> tuple[bool, int, int]` (same contract as `TokenBucketLimiter.check`: allowed, remaining, retry-after seconds); `build_limiter(settings, session_factory) -> TokenBucketLimiter | PostgresTokenBucketLimiter`; CLI `create-key … [--rate-limit N]`.

- [ ] **Step 1: Write the failing tests**

`apps/api/tests/test_ratelimit_postgres.py`:

```python
import threading

import pytest

from moderation_api.db.base import Base
from moderation_api.db.models import RateLimitBucket
from moderation_api.db.session import make_engine, make_session_factory
from moderation_api.ratelimit import (
    PostgresTokenBucketLimiter,
    TokenBucketLimiter,
    build_limiter,
)
from tests.conftest import TEST_DB


def _factory(url: str):
    engine = make_engine(url)
    Base.metadata.create_all(engine)
    return make_session_factory(engine)


def _file_url(tmp_path) -> str:
    return f"sqlite+pysqlite:///{(tmp_path / 'rl.sqlite').as_posix()}"


def test_bucket_allows_then_blocks_and_refills(tmp_path):
    t = [1000.0]
    lim = PostgresTokenBucketLimiter(_factory(_file_url(tmp_path)), clock=lambda: t[0])
    for i in range(3):
        ok, remaining, _ = lim.check("k", per_min=3)
        assert ok and remaining == 2 - i
    ok, remaining, retry = lim.check("k", per_min=3)
    assert not ok and remaining == 0 and retry >= 1
    t[0] += 20.0  # one token every 20 s at 3/min
    assert lim.check("k", per_min=3)[0]


def test_two_replicas_share_one_bucket(tmp_path):
    # Two engines on one database file stand in for two API processes.
    t = [1000.0]
    a = PostgresTokenBucketLimiter(_factory(_file_url(tmp_path)), clock=lambda: t[0])
    b = PostgresTokenBucketLimiter(_factory(_file_url(tmp_path)), clock=lambda: t[0])
    allowed = [(a if i % 2 == 0 else b).check("k", per_min=4)[0] for i in range(8)]
    assert sum(allowed) == 4


def test_lowered_limit_caps_tokens(tmp_path):
    t = [1000.0]
    sf = _factory(_file_url(tmp_path))
    lim = PostgresTokenBucketLimiter(sf, clock=lambda: t[0])
    lim.check("k", per_min=60)
    t[0] += 600
    ok, remaining, _ = lim.check("k", per_min=2)
    assert ok and remaining == 1
    with sf() as db:
        assert db.get(RateLimitBucket, "k").tokens == 1.0


def test_build_limiter(settings, tmp_path):
    sf = _factory(_file_url(tmp_path))
    assert isinstance(build_limiter(settings, sf), TokenBucketLimiter)
    settings.rate_limit_backend = "postgres"
    assert isinstance(build_limiter(settings, sf), PostgresTokenBucketLimiter)
    settings.rate_limit_backend = "redis"
    with pytest.raises(ValueError, match="RATE_LIMIT_BACKEND"):
        build_limiter(settings, sf)


@pytest.mark.skipif(not TEST_DB.startswith("postgresql"), reason="needs Postgres (CI)")
def test_concurrent_replicas_on_postgres():
    sf_a, sf_b = _factory(TEST_DB), _factory(TEST_DB)
    with sf_a() as db:
        db.query(RateLimitBucket).filter(RateLimitBucket.key_id == "k_conc").delete()
        db.commit()

    def clock() -> float:
        return 5000.0  # frozen: no refill during the test

    limiters = [PostgresTokenBucketLimiter(sf, clock=clock) for sf in (sf_a, sf_b)]
    results: list[bool] = []
    lock = threading.Lock()

    def worker(i: int) -> None:
        for _ in range(5):
            ok = limiters[i % 2].check("k_conc", per_min=10)[0]
            with lock:
                results.append(ok)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(results) == 40 and sum(results) == 10


class TestApiWithPostgresBackend:
    @pytest.fixture
    def settings(self, settings):
        settings.rate_limit_backend = "postgres"
        return settings

    def test_429_and_headers(self, client, auth, db, app):
        from moderation_api.db.models import ApiKey

        assert isinstance(app.state.limiter, PostgresTokenBucketLimiter)
        db.query(ApiKey).one().rate_limit_per_min = 2
        db.commit()
        r1 = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
        assert r1.headers["X-RateLimit-Remaining"] == "1"
        client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
        r3 = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
        assert r3.status_code == 429 and int(r3.headers["Retry-After"]) >= 1
```

Append to `apps/api/tests/test_cli.py`:

```python
def test_create_key_with_rate_limit(app, capsys, monkeypatch):
    from moderation_api.db.models import ApiKey

    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["create-user", "--id", "u_rl", "--email", "rl@example.com"])
    main(["create-key", "--user-id", "u_rl", "--name", "load", "--rate-limit", "5"])
    key = capsys.readouterr().out.strip().splitlines()[-1]
    with app.state.session_factory() as db:
        assert db.query(ApiKey).filter(ApiKey.prefix == key[:11]).one().rate_limit_per_min == 5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_ratelimit_postgres.py tests/test_cli.py -q`
Expected: FAIL — `ImportError: cannot import name 'PostgresTokenBucketLimiter'`; CLI `unrecognized arguments: --rate-limit`.

- [ ] **Step 3: Implement the limiter**

In `apps/api/moderation_api/ratelimit.py` add to the imports:

```python
from sqlalchemy import select
from sqlalchemy.dialects import postgresql, sqlite

from moderation_api.db.models import RateLimitBucket
```

and add after `TokenBucketLimiter`:

```python
class PostgresTokenBucketLimiter:
    """Token bucket kept in `rate_limit_buckets`, so every API replica shares it (spec 11).

    One short transaction per request: create the key's row if missing (INSERT ... ON CONFLICT
    DO NOTHING), lock it (SELECT ... FOR UPDATE), refill by elapsed wall-clock seconds, take a
    token. The same statements run on SQLite in tests, which locks the whole file instead.
    """

    def __init__(self, session_factory, clock: Callable[[], float] = time.time) -> None:
        self._sf = session_factory
        self._clock = clock

    @staticmethod
    def _lock(db, key_id: str) -> RateLimitBucket | None:
        stmt = select(RateLimitBucket).where(RateLimitBucket.key_id == key_id).with_for_update()
        return db.execute(stmt).scalar_one_or_none()

    @staticmethod
    def _insert_ignore(db, key_id: str, tokens: float, now: float) -> None:
        dialect = postgresql if db.get_bind().dialect.name == "postgresql" else sqlite
        db.execute(
            dialect.insert(RateLimitBucket)
            .values(key_id=key_id, tokens=tokens, updated_s=now)
            .on_conflict_do_nothing(index_elements=["key_id"])
        )

    def check(self, key_id: str, per_min: int) -> tuple[bool, int, int]:
        rate = per_min / 60.0
        # DECISION: no in-memory fallback when the database is down; the request log needs the
        # database anyway, so the request fails with 500 either way.
        with self._sf() as db, db.begin():
            row = self._lock(db, key_id)
            now = self._clock()
            if row is None:
                self._insert_ignore(db, key_id, float(per_min), now)
                row = self._lock(db, key_id)
            tokens = min(float(per_min), row.tokens + max(0.0, now - row.updated_s) * rate)
            if tokens >= 1.0:
                row.tokens, row.updated_s = tokens - 1.0, now
                return True, int(tokens - 1.0), 0
            row.tokens, row.updated_s = tokens, now
            return False, 0, max(1, math.ceil((1.0 - tokens) / rate))


def build_limiter(settings, session_factory):
    if settings.rate_limit_backend == "memory":
        return TokenBucketLimiter()
    if settings.rate_limit_backend == "postgres":
        return PostgresTokenBucketLimiter(session_factory)
    raise ValueError(f"unknown RATE_LIMIT_BACKEND={settings.rate_limit_backend!r}")
```

In `apps/api/moderation_api/main.py` change the import to `from moderation_api.ratelimit import build_limiter` and replace `app.state.limiter = TokenBucketLimiter()` with:

```python
    app.state.limiter = build_limiter(settings, app.state.session_factory)
```

- [ ] **Step 4: Implement the CLI option**

In `apps/api/moderation_api/cli.py`, in `create_key` add this keyword as the last argument of the `ApiKey(...)` call:

```python
                **({"rate_limit_per_min": args.rate_limit} if args.rate_limit else {}),
```

and in `main()` after the `k.add_argument("--env", ...)` line:

```python
    k.add_argument("--rate-limit", type=int, default=None, help="requests per minute (default 60)")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_ratelimit_postgres.py tests/test_ratelimit.py tests/test_cli.py -q`
Expected: PASS (the Postgres concurrency test is skipped locally and runs in CI's Postgres step). Then `make test` — PASS.

- [ ] **Step 6: Spec notes**

In `docs/spec/02-api-contract.md`, under `## Rate limiting` add the bullet: `- <!-- added during Phase 6 --> With RATE_LIMIT_BACKEND=postgres the bucket lives in the database and is shared by all API replicas; with memory (default) each process has its own bucket.` (format `RATE_LIMIT_BACKEND`, `postgres`, `memory` as code).

In `docs/spec/11-infra-devops-observability.md`, in the env table row for `RATE_LIMIT_BACKEND`, append to the description: `<!-- added during Phase 6 --> postgres stores buckets in rate_limit_buckets (one locked row per key per request); use it whenever more than one API process serves traffic` (names as code).

- [ ] **Step 7: Commit**

```bash
make fmt && make lint
git add apps/api/moderation_api/ratelimit.py apps/api/moderation_api/main.py apps/api/moderation_api/cli.py apps/api/tests/test_ratelimit_postgres.py apps/api/tests/test_cli.py docs/spec/02-api-contract.md docs/spec/11-infra-devops-observability.md
git commit -m "feat(api): Postgres-backed token bucket shared across API replicas"
```

### Task 7: Materialise `usage_daily` nightly

**Files:**
- Create: `apps/api/moderation_api/services/usage.py`, `apps/api/tests/test_usage_rollup.py`, `.github/workflows/usage-rollup.yml`
- Modify: `apps/api/moderation_api/cli.py`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Consumes: `UsageDaily` (Task 5), `RequestRecord`, test helper `ops_request` (Task 2).
- Produces: `as_date(v) -> date`; `usage_rows(db, start: date, end: date, api_key_id: str | None = None) -> list[tuple[date, str, str, str, int]]` (day, api_key_id, endpoint, label, count) aggregated live from `requests`; `materialise_day(db, day: date) -> int` (rows written; replaces that day); `watermark(db) -> date | None` (latest `usage_daily.date`); `pending_days(db, today: date) -> list[date]`; `rollup(db, today: date) -> list[date]`; CLI `rollup-usage [--date YYYY-MM-DD]`.

- [ ] **Step 1: Write the failing test**

`apps/api/tests/test_usage_rollup.py`:

```python
from datetime import UTC, date, datetime

from moderation_api.cli import main
from moderation_api.db.models import UsageDaily
from moderation_api.services.usage import materialise_day, pending_days, rollup, watermark
from tests.helpers_ops import ops_request


def _at(d: int, h: int = 10) -> datetime:
    return datetime(2026, 12, d, h, tzinfo=UTC)


def _seed(db):
    db.add(ops_request("req_a", label="hate", created_at=_at(7)))
    db.add(ops_request("req_b", label="hate", created_at=_at(7, 23)))
    db.add(ops_request("req_c", label="neutral", endpoint="image", created_at=_at(7)))
    db.add(ops_request("req_d", label="neutral", created_at=_at(8)))
    db.commit()


def _rows(db, day):
    rows = db.query(UsageDaily).filter(UsageDaily.date == day).all()
    return sorted((r.api_key_id, r.endpoint, r.label, r.count) for r in rows)


def test_materialise_day_counts_one_day_and_is_idempotent(db, api_key):
    _seed(db)
    assert materialise_day(db, date(2026, 12, 7)) == 2
    expected = [("key_test", "image", "neutral", 1), ("key_test", "text", "hate", 2)]
    assert _rows(db, date(2026, 12, 7)) == expected
    materialise_day(db, date(2026, 12, 7))
    assert _rows(db, date(2026, 12, 7)) == expected
    assert _rows(db, date(2026, 12, 8)) == []


def test_pending_days_and_rollup(db, api_key):
    assert pending_days(db, date(2026, 12, 10)) == []  # no requests at all
    _seed(db)
    assert pending_days(db, date(2026, 12, 10)) == [date(2026, 12, d) for d in (7, 8, 9)]
    assert rollup(db, date(2026, 12, 10)) == [date(2026, 12, d) for d in (7, 8, 9)]
    assert watermark(db) == date(2026, 12, 8)  # the 9th had no traffic, so no rows
    assert pending_days(db, date(2026, 12, 10)) == [date(2026, 12, 9)]
    assert pending_days(db, date(2026, 12, 9)) == []


def test_cli_rollup(app, db, api_key, capsys, monkeypatch):
    _seed(db)
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["rollup-usage", "--date", "2026-12-08"])
    assert _rows(db, date(2026, 12, 8)) == [("key_test", "text", "neutral", 1)]
    assert "2026-12-08" in capsys.readouterr().out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_usage_rollup.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'moderation_api.services.usage'`.

- [ ] **Step 3: Implement the service**

`apps/api/moderation_api/services/usage.py`:

```python
"""Daily usage per key (spec 03 `usage_daily`): live aggregation and nightly materialisation."""

from datetime import date, timedelta

from sqlalchemy import Date, delete, func
from sqlalchemy.orm import Session

from moderation_api.db.models import RequestRecord, UsageDaily


def as_date(v) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v)[:10])


def _day():
    # Typed as Date so bounds bind as DATE on Postgres (psycopg 3 does not cast VARCHAR).
    return func.date(RequestRecord.created_at, type_=Date)


def usage_rows(
    db: Session, start: date, end: date, api_key_id: str | None = None
) -> list[tuple[date, str, str, str, int]]:
    day = _day()
    q = db.query(
        day, RequestRecord.api_key_id, RequestRecord.endpoint, RequestRecord.label, func.count()
    )
    if api_key_id is not None:
        q = q.filter(RequestRecord.api_key_id == api_key_id)
    q = q.filter(day >= start, day <= end).group_by(
        day, RequestRecord.api_key_id, RequestRecord.endpoint, RequestRecord.label
    )
    return [(as_date(d), k, e, lbl, n) for d, k, e, lbl, n in q.all()]


def materialise_day(db: Session, day: date) -> int:
    rows = usage_rows(db, day, day)
    db.execute(delete(UsageDaily).where(UsageDaily.date == day))
    db.add_all(
        UsageDaily(api_key_id=k, date=d, endpoint=e, label=lbl, count=n)
        for d, k, e, lbl, n in rows
    )
    db.commit()
    return len(rows)


def watermark(db: Session) -> date | None:
    last = db.query(func.max(UsageDaily.date)).scalar()
    return as_date(last) if last is not None else None


def pending_days(db: Session, today: date) -> list[date]:
    """Days after the watermark up to yesterday; from the first request day when empty."""
    last = watermark(db)
    if last is not None:
        start = last + timedelta(days=1)
    else:
        first = db.query(func.min(_day())).scalar()
        if first is None:
            return []
        start = as_date(first)
    return [start + timedelta(days=i) for i in range((today - start).days)]


def rollup(db: Session, today: date) -> list[date]:
    days = pending_days(db, today)
    for d in days:
        materialise_day(db, d)
    return days
```

- [ ] **Step 4: CLI and workflow**

In `apps/api/moderation_api/cli.py` make sure `from datetime import UTC, date, datetime` is imported (merge with Phase 3's `from datetime import UTC, datetime`) and add `from moderation_api.services.usage import materialise_day, rollup`, plus:

```python
def rollup_usage(args) -> None:
    with _session_factory()() as db:
        if args.date:
            day = date.fromisoformat(args.date)
            n = materialise_day(db, day)
            print(f"usage_daily {day}: {n} rows")
            return
        days = rollup(db, datetime.now(UTC).date())
    print("usage_daily materialised:", ", ".join(d.isoformat() for d in days) or "nothing pending")
```

and in `main()`:

```python
    r = sub.add_parser("rollup-usage", help="materialise usage_daily up to yesterday (UTC)")
    r.add_argument("--date", default=None, help="redo one day, YYYY-MM-DD")
    r.set_defaults(fn=rollup_usage)
```

`.github/workflows/usage-rollup.yml`:

```yaml
name: usage-rollup
# Nightly (UTC) materialisation of usage_daily (spec 03); catches up missed nights.
on:
  schedule:
    - cron: "27 0 * * *"
  workflow_dispatch:
concurrency: { group: usage-rollup, cancel-in-progress: false }
jobs:
  rollup:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install ./apps/api
      - name: rollup
        env:
          DATABASE_URL: ${{ secrets.DATABASE_URL }}
        run: |
          test -n "$DATABASE_URL" || { echo "set repository secret DATABASE_URL (Supabase pooler URI)"; exit 1; }
          cd apps/api && python -m moderation_api.cli rollup-usage
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_usage_rollup.py tests/test_cli.py -q`
Expected: PASS. Then `make test` — PASS.

- [ ] **Step 6: Spec note**

In `docs/spec/11-infra-devops-observability.md`, after the CI section add:

```markdown
## Scheduled jobs

<!-- added during Phase 6 -->

| workflow | schedule (UTC) | command | secret |
| --- | --- | --- | --- |
| `purge-inputs.yml` (Phase 3) | 03:17 daily | `python -m moderation_api.cli purge-inputs` | `DATABASE_URL` |
| `usage-rollup.yml` | 00:27 daily | `python -m moderation_api.cli rollup-usage` | `DATABASE_URL` |
```

- [ ] **Step 7: Commit**

```bash
make fmt && make lint
git add apps/api/moderation_api/services/usage.py apps/api/moderation_api/cli.py apps/api/tests/test_usage_rollup.py .github/workflows/usage-rollup.yml docs/spec/11-infra-devops-observability.md
git commit -m "feat(api): nightly usage_daily materialisation with catch-up"
```

### Task 8: `/v1/usage` reads `usage_daily`

**Files:**
- Modify: `apps/api/moderation_api/routers/usage.py`, `apps/api/tests/test_usage.py`, `docs/spec/02-api-contract.md`

**Interfaces:**
- Consumes: `as_date`, `usage_rows`, `watermark` (Task 7); `UsageDaily`.
- Produces: unchanged `GET /v1/usage` contract; days ≤ watermark come from `usage_daily`, later days from `requests`.

- [ ] **Step 1: Write the failing tests**

Append to `apps/api/tests/test_usage.py`:

```python
from datetime import UTC, date, datetime, timedelta

from moderation_api.db.models import UsageDaily
from tests.helpers_ops import ops_request


def _ud(key_id, day, label, count):
    return UsageDaily(api_key_id=key_id, date=day, endpoint="text", label=label, count=count)


def test_usage_reads_materialised_days(client, auth, db):
    today = datetime.now(UTC).date()
    yesterday = today - timedelta(days=1)
    # Only usage_daily knows about yesterday: proves the router reads the table.
    db.add(_ud("key_test", yesterday, "hate", 7))
    db.commit()
    client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth)
    b = client.get("/v1/usage", headers=auth).json()
    days = {d["date"]: d for d in b["days"]}
    assert days[yesterday.isoformat()]["by_label"]["hate"] == 7
    assert days[yesterday.isoformat()]["requests"] == 7
    assert days[today.isoformat()]["requests"] == 1
    assert b["total"] == 8


def test_days_after_watermark_are_computed_live(client, auth, db):
    today = datetime.now(UTC).date()
    old = today - timedelta(days=3)
    db.add(_ud("key_test", old, "neutral", 2))
    two_days_ago = datetime.now(UTC) - timedelta(days=2)
    db.add(ops_request("req_live", label="offensive", created_at=two_days_ago))
    db.commit()
    days = {d["date"]: d for d in client.get("/v1/usage", headers=auth).json()["days"]}
    assert days[old.isoformat()]["requests"] == 2
    assert days[two_days_ago.date().isoformat()]["by_label"]["offensive"] == 1


def test_other_keys_rows_are_not_shown(client, auth, db):
    db.add(_ud("key_other", datetime.now(UTC).date() - timedelta(days=1), "hate", 9))
    db.commit()
    assert client.get("/v1/usage", headers=auth).json()["total"] == 0


def test_from_to_bounds_apply_to_materialised_days(client, auth, db):
    db.add(_ud("key_test", date(2026, 1, 1), "hate", 4))
    db.commit()
    assert client.get("/v1/usage?from=2026-01-02&to=2026-01-05", headers=auth).json()["total"] == 0
    assert client.get("/v1/usage?from=2026-01-01&to=2026-01-01", headers=auth).json()["total"] == 4
```

(`two_days_ago` can fall on the day before `old + 1` only if the test straddles midnight UTC; that is acceptable flakiness of seconds per day. If it bites, freeze the date with a fixed `to` query parameter.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_usage.py -q`
Expected: FAIL — `test_usage_reads_materialised_days` finds no entry for yesterday (`KeyError`).

- [ ] **Step 3: Implement**

Replace `apps/api/moderation_api/routers/usage.py` with:

```python
from datetime import UTC, date, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.db.models import UsageDaily
from moderation_api.db.session import get_db
from moderation_api.detectors.base import LABELS
from moderation_api.schemas.usage import UsageDay, UsageResponse
from moderation_api.services.usage import as_date, usage_rows, watermark

router = APIRouter(prefix="/v1")


def _rows(db: Session, key_id: str, from_: date, to: date) -> list[tuple[date, str, str, int]]:
    """Days up to the usage_daily watermark from the table; later days live from requests."""
    mark = watermark(db)
    rows: list[tuple[date, str, str, int]] = []
    if mark is not None and from_ <= mark:
        stored = (
            db.query(UsageDaily.date, UsageDaily.endpoint, UsageDaily.label, UsageDaily.count)
            .filter(UsageDaily.api_key_id == key_id)
            .filter(UsageDaily.date >= from_, UsageDaily.date <= min(to, mark))
            .all()
        )
        rows += [(as_date(d), e, lbl, n) for d, e, lbl, n in stored]
    live_from = max(from_, mark + timedelta(days=1)) if mark is not None else from_
    if live_from <= to:
        rows += [(d, e, lbl, n) for d, _k, e, lbl, n in usage_rows(db, live_from, to, key_id)]
    return rows


@router.get("/usage", response_model=UsageResponse, response_model_by_alias=True)
def usage(
    key: ApiKeyContext = Depends(require_api_key),
    db: Session = Depends(get_db),
    from_: date | None = Query(default=None, alias="from"),
    to: date | None = None,
) -> UsageResponse:
    to = to or datetime.now(UTC).date()
    from_ = from_ or (to - timedelta(days=30))
    days: dict[str, UsageDay] = {}
    for d, endpoint, label, n in _rows(db, key.id, from_, to):
        u = days.setdefault(
            d.isoformat(),
            UsageDay(
                date=d.isoformat(),
                requests=0,
                by_endpoint={},
                by_label={lbl: 0 for lbl in LABELS},
            ),
        )
        u.requests += n
        u.by_endpoint[endpoint] = u.by_endpoint.get(endpoint, 0) + n
        u.by_label[label] = u.by_label.get(label, 0) + n
    return UsageResponse(
        key_prefix=key.prefix,
        **{"from": from_.isoformat()},
        to=to.isoformat(),
        days=sorted(days.values(), key=lambda x: x.date),
        total=sum(u.requests for u in days.values()),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_usage.py tests/test_usage_rollup.py -q`
Expected: PASS. Then `make test` — PASS (the console E2E suite also reads `/v1/usage`; CI runs it).

- [ ] **Step 5: Spec note**

In `docs/spec/02-api-contract.md`, under `## GET /v1/usage` add: `<!-- added during Phase 6 --> Days up to the latest materialised day are read from usage_daily (nightly job); later days, normally today, are counted from requests at request time. Days are UTC.` (table names as code).

- [ ] **Step 6: Commit**

```bash
make fmt && make lint
git add apps/api/moderation_api/routers/usage.py apps/api/tests/test_usage.py docs/spec/02-api-contract.md
git commit -m "feat(api): /v1/usage reads usage_daily and counts only recent days live"
```

---

## Track C — Image detector as a service

### Task 9: Wire format and the detector server

**Files:**
- Create: `apps/api/moderation_api/detectors/wire.py`, `apps/api/moderation_api/detector_server.py`, `apps/api/tests/test_detector_server.py`
- Modify: `apps/api/moderation_api/settings.py`, `apps/api/.env.example`

**Interfaces:**
- Consumes: `DetectorRegistry`, `DetectorTimeout`, `InvalidImage`.
- Produces: `WireInput(image_base64, caption, language, text, normalized_text)` (all optional); `encode_input(inp: DetectorInput) -> dict`; `decode_input(body: WireInput) -> DetectorInput`; `create_detector_app(settings: Settings | None = None) -> FastAPI` serving `GET /health`, `POST /v1/predict`, `POST /v1/explain`, with `app.state.registry`; no module-level app (run with `uvicorn --factory moderation_api.detector_server:create_detector_app`). Settings `detector_shared_token: str = ""` and `image_device: str = "cpu"` (the latter used in Task 11).

- [ ] **Step 1: Write the failing test**

`apps/api/tests/test_detector_server.py`:

```python
import pytest
from fastapi.testclient import TestClient

from moderation_api.detector_server import create_detector_app
from moderation_api.detectors.base import DetectorInput, DetectorOutput
from moderation_api.detectors.image_utils import InvalidImage
from moderation_api.detectors.wire import WireInput, decode_input, encode_input

H = {"Authorization": "Bearer s3cret"}
IMG = b"\x89PNG\r\n\x1a\nstubhate"


@pytest.fixture
def server(settings):
    settings.image_detector = "stub"
    settings.detector_shared_token = "s3cret"
    return TestClient(create_detector_app(settings))


def test_wire_roundtrip():
    inp = DetectorInput(image=IMG, caption="c", language="en", text="t", normalized_text="t")
    assert decode_input(WireInput(**encode_input(inp))) == inp


def test_health(server):
    r = server.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "detector": "image",
        "version": "image-stub-0.0.1",
        "device": "cpu",
    }


def test_predict(server):
    body = encode_input(DetectorInput(image=IMG, caption="x stubhate"))
    r = server.post("/v1/predict", json=body, headers=H)
    assert r.status_code == 200, r.text
    out = DetectorOutput.model_validate(r.json())
    assert out.label == "hate" and out.model_version == "image-stub-0.0.1"


def test_token_required(server):
    body = encode_input(DetectorInput(image=IMG))
    assert server.post("/v1/predict", json=body).status_code == 401
    wrong = {"Authorization": "Bearer no"}
    assert server.post("/v1/predict", json=body, headers=wrong).status_code == 401


def test_invalid_image_is_415(server):
    def bad(inp):
        raise InvalidImage("not an image")

    server.app.state.registry.get("image").predict = bad
    r = server.post("/v1/predict", json=encode_input(DetectorInput(image=b"x")), headers=H)
    assert r.status_code == 415 and r.json()["error"] == "invalid_image"


def test_explain(server):
    inp = encode_input(DetectorInput(image=IMG, caption="x stubhate"))
    out = server.post("/v1/predict", json=inp, headers=H).json()
    r = server.post("/v1/explain", json={"input": inp, "output": out}, headers=H)
    assert r.status_code == 200 and r.json()["method"] == "stub"


def test_without_image_detector_health_is_503(settings):
    settings.image_detector = "none"
    r = TestClient(create_detector_app(settings)).get("/health")
    assert r.status_code == 503 and r.json()["status"] == "missing"


def test_never_proxies_to_itself(settings):
    settings.image_detector = "stub"
    settings.image_detector_url = "http://elsewhere:8001"
    srv = create_detector_app(settings)
    assert type(srv.state.registry.get("image")).__name__ == "StubImageDetector"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_detector_server.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'moderation_api.detector_server'`.

- [ ] **Step 3: Implement**

In `apps/api/moderation_api/settings.py`, after `image_detector_timeout_s: float = 15.0` add:

```python
    # Bearer token between the API and a remote detector (detector_server); empty = no auth.
    detector_shared_token: str = ""
    image_device: str = "cpu"  # "cpu" or "cuda" for IMAGE_DETECTOR=clip
```

In `apps/api/.env.example`, after `IMAGE_DETECTOR_TIMEOUT_S=15` add the lines `DETECTOR_SHARED_TOKEN=` and `IMAGE_DEVICE=cpu`.

`apps/api/moderation_api/detectors/wire.py`:

```python
"""JSON wire format between the API (HttpDetector) and detector_server."""

import base64

from pydantic import BaseModel

from moderation_api.detectors.base import DetectorInput


class WireInput(BaseModel):
    image_base64: str | None = None
    caption: str | None = None
    language: str | None = None
    text: str | None = None
    normalized_text: str | None = None


def encode_input(inp: DetectorInput) -> dict:
    return WireInput(
        image_base64=base64.b64encode(inp.image).decode() if inp.image is not None else None,
        caption=inp.caption,
        language=inp.language,
        text=inp.text,
        normalized_text=inp.normalized_text,
    ).model_dump()


def decode_input(body: WireInput) -> DetectorInput:
    return DetectorInput(
        image=base64.b64decode(body.image_base64) if body.image_base64 is not None else None,
        caption=body.caption,
        language=body.language,
        text=body.text,
        normalized_text=body.normalized_text,
    )
```

`apps/api/moderation_api/detector_server.py`:

```python
"""Serves the locally loaded image detector over HTTP (spec 07 Serving, spec 11 image-detector).

Run: uvicorn --factory moderation_api.detector_server:create_detector_app --port 8001. Reads the same settings as the API
(TEXT_DETECTOR, IMAGE_DETECTOR, IMAGE_MODEL_PATH, IMAGE_DEVICE, DETECTOR_SHARED_TOKEN); it does
not use the database.
"""

import hmac

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from moderation_api.detectors.base import DetectorOutput
from moderation_api.detectors.image_utils import InvalidImage
from moderation_api.detectors.registry import DetectorRegistry, DetectorTimeout
from moderation_api.detectors.wire import WireInput, decode_input
from moderation_api.settings import Settings, get_settings


class ExplainBody(BaseModel):
    input: WireInput
    output: DetectorOutput


class _Unauthorized(Exception):
    pass


def _require_token(request: Request) -> None:
    token = request.app.state.settings.detector_shared_token
    if not token:
        return
    given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(given, token):
        raise _Unauthorized()


def create_detector_app(settings: Settings | None = None) -> FastAPI:
    # Never proxy to another detector server: this process runs the model itself.
    settings = (settings or get_settings()).model_copy(update={"image_detector_url": ""})
    app = FastAPI(title="Moderation image detector", version="1.0.0")
    app.state.settings = settings
    registry = DetectorRegistry(settings)
    registry.load_all()
    app.state.registry = registry

    @app.exception_handler(_Unauthorized)
    async def _unauth(request, exc):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    @app.exception_handler(InvalidImage)
    async def _invalid(request, exc):
        return JSONResponse({"error": "invalid_image", "detail": str(exc)}, status_code=415)

    @app.exception_handler(DetectorTimeout)
    async def _timeout(request, exc):
        return JSONResponse({"error": "timeout", "detail": str(exc)}, status_code=503)

    @app.get("/health")
    def health() -> JSONResponse:
        status = registry.health().get("image", "missing")
        body = {
            "status": status,
            "detector": "image",
            "version": registry.get("image").version if registry.has("image") else "",
            "device": settings.image_device,
        }
        return JSONResponse(body, status_code=200 if status == "ok" else 503)

    @app.post("/v1/predict", dependencies=[Depends(_require_token)])
    def predict(body: WireInput) -> dict:
        out = registry.run("image", decode_input(body), settings.image_detector_timeout_s)
        return out.model_dump()

    @app.post("/v1/explain", dependencies=[Depends(_require_token)])
    def explain(body: ExplainBody) -> dict:
        return registry.explain("image", decode_input(body.input), body.output).model_dump()

    return app
```

(No module-level `app`: uvicorn builds it with `--factory`, so importing the module in tests never loads a model from a developer's `.env`.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_detector_server.py -q`
Expected: PASS (8 tests). Then `make test` — PASS.

- [ ] **Step 5: Commit**

```bash
make fmt && make lint
git add apps/api/moderation_api/detectors/wire.py apps/api/moderation_api/detector_server.py apps/api/moderation_api/settings.py apps/api/.env.example apps/api/tests/test_detector_server.py
git commit -m "feat(api): detector server exposing the image detector over HTTP"
```

### Task 10: `HttpDetector` and registry wiring

**Files:**
- Create: `apps/api/moderation_api/detectors/http.py`, `apps/api/tests/test_http_detector.py`
- Modify: `apps/api/pyproject.toml`, `apps/api/moderation_api/detectors/registry.py`, `apps/api/moderation_api/errors.py`, `docs/spec/04-detector-interface.md`, `docs/spec/07-image-detector.md`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Consumes: Task 9 wire format and server.
- Produces: `DetectorUnavailable(Exception)` in `registry.py` (→ 503 `detector_unavailable`); `HttpDetector(name: str, base_url: str, *, timeout_s: float, token: str = "", clock=time.monotonic)` implementing `Detector` plus `explain()`, attribute `_client` (an `httpx.Client`); module function `_make_client(base_url: str, timeout_s: float) -> httpx.Client` (patched in tests); `HEALTH_TTL_S = 10.0`. Registry: `IMAGE_DETECTOR_URL` set ⇒ `HttpDetector("image", url, timeout_s=IMAGE_DETECTOR_TIMEOUT_S, token=DETECTOR_SHARED_TOKEN)`.

- [ ] **Step 1: Write the failing test**

`apps/api/tests/test_http_detector.py`:

```python
import base64

import httpx
import pytest
from fastapi.testclient import TestClient

from moderation_api.detector_server import create_detector_app
from moderation_api.detectors.base import DetectorInput
from moderation_api.detectors.http import HttpDetector
from moderation_api.detectors.image_utils import InvalidImage
from moderation_api.detectors.registry import DetectorRegistry, DetectorUnavailable
from moderation_api.settings import Settings
from tests.conftest import TEST_DB

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@pytest.fixture
def remote():
    s = Settings(
        _env_file=None,
        env="test",
        text_detector="stub",
        image_detector="stub",
        detector_shared_token="tok",
        database_url=TEST_DB,
    )
    return TestClient(create_detector_app(s))


def _patch_client(monkeypatch, client):
    monkeypatch.setattr("moderation_api.detectors.http._make_client", lambda url, t: client)


def _detector(monkeypatch, client, token="tok", **kw):
    _patch_client(monkeypatch, client)
    d = HttpDetector("image", "http://image-detector:8001", timeout_s=5, token=token, **kw)
    d.load()
    return d


def _down_client():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    return httpx.Client(base_url="http://image-detector:8001", transport=httpx.MockTransport(refuse))


def test_predict_and_explain_through_http(monkeypatch, remote):
    d = _detector(monkeypatch, remote)
    assert d.version == "image-stub-0.0.1" and d.health()
    inp = DetectorInput(image=PNG, caption="you stubhate")
    out = d.predict(inp)
    assert out.label == "hate" and out.model_version == "image-stub-0.0.1"
    assert d.explain(inp, out).method == "stub"


def test_wrong_token_is_unavailable(monkeypatch, remote):
    d = _detector(monkeypatch, remote, token="nope")
    with pytest.raises(DetectorUnavailable, match="401"):
        d.predict(DetectorInput(image=PNG))


def test_remote_415_becomes_invalid_image(monkeypatch, remote):
    def bad(inp):
        raise InvalidImage("not an image")

    remote.app.state.registry.get("image").predict = bad
    with pytest.raises(InvalidImage):
        _detector(monkeypatch, remote).predict(DetectorInput(image=b"x"))


def test_remote_down_does_not_block_start(monkeypatch):
    d = _detector(monkeypatch, _down_client())
    assert not d.health() and d.version == ""
    with pytest.raises(DetectorUnavailable, match="unreachable"):
        d.predict(DetectorInput(image=PNG))


def test_health_is_cached(monkeypatch, remote):
    t = [0.0]
    d = _detector(monkeypatch, remote, clock=lambda: t[0])
    calls = []
    real_get = remote.get
    monkeypatch.setattr(remote, "get", lambda *a, **k: calls.append(1) or real_get(*a, **k))
    d.health()
    d.health()
    assert calls == []
    t[0] = 11.0
    d.health()
    assert calls == [1]


def test_registry_builds_http_detector_when_url_set(monkeypatch, settings):
    _patch_client(monkeypatch, _down_client())
    settings.image_detector = "clip"  # ignored: the URL wins
    settings.image_detector_url = "http://image-detector:8001"
    r = DetectorRegistry(settings)
    r.load_all()
    assert isinstance(r.get("image"), HttpDetector)
    assert r.health()["image"] == "error"


class TestApiThroughRemoteImageDetector:
    @pytest.fixture
    def settings(self, settings, monkeypatch, remote):
        _patch_client(monkeypatch, remote)
        settings.image_detector_url = "http://image-detector:8001"
        settings.detector_shared_token = "tok"
        return settings

    def _post(self, client, auth, caption="you stubhate"):
        body = {"image_base64": base64.b64encode(PNG).decode(), "caption": caption}
        return client.post("/v1/moderate/image", json=body, headers=auth)

    def test_moderate_image_via_http(self, client, auth):
        r = self._post(client, auth)
        assert r.status_code == 200, r.text
        assert r.json()["model_version"] == "image-stub-0.0.1"
        assert r.json()["decision"]["label"] == "hate"
        assert client.get("/health").json()["detectors"]["image"] == "ok"

    def test_remote_down_is_503(self, client, auth, app):
        app.state.registry.get("image")._client = _down_client()
        r = self._post(client, auth)
        assert r.status_code == 503 and r.json()["type"].endswith("/detector_unavailable")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_http_detector.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'moderation_api.detectors.http'`.

- [ ] **Step 3: Implement**

In `apps/api/pyproject.toml` add `"httpx>=0.27",` to runtime `dependencies` (keep it in `dev` too).

In `apps/api/moderation_api/detectors/registry.py`, under `class DetectorTimeout(Exception)` add:

```python
class DetectorUnavailable(Exception):
    """A detector could not be reached or answered with an error (→ 503)."""
```

In `load_all`, replace the first image branch line `if s.image_detector == "stub":` with:

```python
        if s.image_detector_url:
            # DECISION: the URL wins over IMAGE_DETECTOR (spec 11: HttpDetector when URL set).
            from moderation_api.detectors.http import HttpDetector

            img: Detector | None = HttpDetector(
                "image",
                s.image_detector_url,
                timeout_s=s.image_detector_timeout_s,
                token=s.detector_shared_token,
            )
        elif s.image_detector == "stub":
```

and change the following line `img: Detector | None = StubImageDetector()` to `img = StubImageDetector()` (the annotation moved up).

In `apps/api/moderation_api/errors.py` change the import to `from moderation_api.detectors.registry import DetectorTimeout, DetectorUnavailable` and add after the `DetectorTimeout` handler:

```python
    @app.exception_handler(DetectorUnavailable)
    async def _unavailable(request: Request, exc: DetectorUnavailable):
        return problem(request, 503, "detector_unavailable", str(exc))
```

`apps/api/moderation_api/detectors/http.py`:

```python
"""A detector that runs in another process (spec 07 Serving; compose service image-detector)."""

import logging
import time

import httpx

from moderation_api.detectors.base import DetectorInput, DetectorOutput, Explanation
from moderation_api.detectors.image_utils import InvalidImage
from moderation_api.detectors.registry import DetectorUnavailable
from moderation_api.detectors.wire import encode_input

log = logging.getLogger(__name__)
HEALTH_TTL_S = 10.0


def _make_client(base_url: str, timeout_s: float) -> httpx.Client:
    return httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)


class HttpDetector:
    def __init__(
        self, name: str, base_url: str, *, timeout_s: float, token: str = "", clock=time.monotonic
    ) -> None:
        self.name = name
        self.version = ""
        self._url = base_url
        self._client = _make_client(base_url, timeout_s)
        self._token = token
        self._clock = clock
        self._healthy = False
        self._checked_at: float | None = None

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._token}"} if self._token else {}

    def load(self) -> None:
        # DECISION: start even when the remote is down, so text keeps working; /health shows
        # "error" and image requests get 503 until it answers.
        if not self._check():
            log.warning("%s detector at %s is not reachable yet", self.name, self._url)

    def _check(self) -> bool:
        try:
            r = self._client.get("/health", timeout=2.0)
            self._healthy = r.status_code == 200
            if self._healthy:
                self.version = r.json().get("version", self.version)
        except (httpx.HTTPError, ValueError):
            self._healthy = False
        self._checked_at = self._clock()
        return self._healthy

    def health(self) -> bool:
        if self._checked_at is None or self._clock() - self._checked_at >= HEALTH_TTL_S:
            return self._check()
        return self._healthy

    def _post(self, path: str, body: dict) -> dict:
        try:
            r = self._client.post(path, json=body, headers=self._headers())
        except httpx.HTTPError as e:
            raise DetectorUnavailable(
                f"{self.name} detector unreachable ({type(e).__name__})"
            ) from e
        if r.status_code == 415:
            raise InvalidImage("remote detector could not decode the image")
        if r.status_code != 200:
            raise DetectorUnavailable(f"{self.name} detector returned {r.status_code}")
        return r.json()

    def predict(self, inp: DetectorInput) -> DetectorOutput:
        out = DetectorOutput.model_validate(self._post("/v1/predict", encode_input(inp)))
        self.version = out.model_version
        return out

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        return [self.predict(i) for i in inps]

    def explain(self, inp: DetectorInput, out: DetectorOutput) -> Explanation:
        body = {"input": encode_input(inp), "output": out.model_dump()}
        return Explanation.model_validate(self._post("/v1/explain", body))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_http_detector.py tests/test_detector_server.py tests/test_detectors.py tests/test_image_endpoint.py tests/test_errors.py -q`
Expected: PASS. Then `make test` — PASS.

- [ ] **Step 5: Spec notes**

In `docs/spec/04-detector-interface.md`, in the registry configuration table add the row `` | `IMAGE_DETECTOR_URL` | URL of a detector server | empty | `` and below the table:

```markdown
<!-- added during Phase 6 --> `HttpDetector` (`detectors/http.py`) implements `Detector` and `explain()` by calling a detector server (`moderation_api/detector_server.py`): `GET /health` → `{status, detector, version, device}`; `POST /v1/predict` with `{image_base64, caption, language, text, normalized_text}` → `DetectorOutput`; `POST /v1/explain` with `{input, output}` → `Explanation`; header `Authorization: Bearer <DETECTOR_SHARED_TOKEN>` when set. When `IMAGE_DETECTOR_URL` is set it replaces `IMAGE_DETECTOR`. Its `load()` does not fail when the remote is down; `/health` shows `"error"` (checked at most every 10 s) and calls raise `DetectorUnavailable` (→ 503). A remote 415 becomes `InvalidImage` (→ 415).
```

In `docs/spec/07-image-detector.md`, at the end of `## Serving` add: `<!-- added during Phase 6 --> Done: apps/api/Dockerfile.image runs uvicorn --factory moderation_api.detector_server:create_detector_app on port 8001; the API sets IMAGE_DETECTOR_URL (and DETECTOR_SHARED_TOKEN on both sides). The API image then no longer needs torch (WITH_IMAGE=0).` (paths and names as code).

In `docs/spec/11-infra-devops-observability.md`, add an env table row: `` | `DETECTOR_SHARED_TOKEN` | `` | bearer token between the API and a detector server; required by the server when set <!-- added during Phase 6 --> | ``.

- [ ] **Step 6: Commit**

```bash
make fmt && make lint
git add apps/api/pyproject.toml apps/api/moderation_api/detectors/http.py apps/api/moderation_api/detectors/registry.py apps/api/moderation_api/errors.py apps/api/tests/test_http_detector.py docs/spec/04-detector-interface.md docs/spec/07-image-detector.md docs/spec/11-infra-devops-observability.md
git commit -m "feat(api): HttpDetector for a remote image detector container"
```

### Task 11: `IMAGE_DEVICE` for the GPU deployment

**Files:**
- Create: `apps/api/tests/test_image_device.py`
- Modify: `apps/api/moderation_api/detectors/image_clip.py`, `apps/api/moderation_api/detectors/registry.py`, `docs/spec/07-image-detector.md`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Consumes: `Settings.image_device` (Task 9).
- Produces: `ImageClipDetector(path, text_detector, threads=2, defer_explanations=True, ocr=None, device="cpu")` with attribute `device`; `load()` raises `RuntimeError` when `device` starts with `cuda` and CUDA is not available; the registry passes `device=s.image_device`.

- [ ] **Step 1: Write the failing test**

`apps/api/tests/test_image_device.py`:

```python
import pytest

from moderation_api.detectors.registry import DetectorRegistry
from moderation_api.detectors.stub import StubTextDetector


def test_registry_passes_device(monkeypatch, settings):
    seen = {}

    class Fake:
        name, version = "image", "fake"

        def __init__(self, path, **kw):
            seen.update(kw)

        def load(self):
            pass

        def health(self):
            return True

    monkeypatch.setattr("moderation_api.detectors.image_clip.ImageClipDetector", Fake)
    settings.image_detector = "clip"
    settings.image_device = "cuda"
    DetectorRegistry(settings).load_all()
    assert seen["device"] == "cuda"


def test_cuda_without_cuda_fails_at_load(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")  # load() imports it before the device check
    from moderation_api.detectors.image_clip import ImageClipDetector

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    d = ImageClipDetector(tmp_path, StubTextDetector(), device="cuda")
    with pytest.raises(RuntimeError, match="CUDA"):
        d.load()


def test_default_device_is_cpu(tmp_path):
    from moderation_api.detectors.image_clip import ImageClipDetector

    assert ImageClipDetector(tmp_path, StubTextDetector()).device == "cpu"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_image_device.py -q`
Expected: FAIL — `KeyError: 'device'` and `AttributeError: ... has no attribute 'device'`.

- [ ] **Step 3: Implement**

In `apps/api/moderation_api/detectors/image_clip.py`:

1. Constructor:

```python
    def __init__(
        self, path, text_detector, threads=2, defer_explanations=True, ocr=None, device="cpu"
    ):
        self.path = Path(path)
        self.text = text_detector
        self.threads = threads
        self.defer = defer_explanations
        self._ocr = ocr
        self.device = device
        self.version = ""
        self.clip = None
```

2. In `load()`, directly after `torch.set_num_threads(self.threads)`:

```python
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"IMAGE_DEVICE={self.device} but CUDA is not available")
```

   then change `self.clip = CLIPModel.from_pretrained(clip_dir).eval()` to `self.clip = CLIPModel.from_pretrained(clip_dir).eval().to(self.device)`; in the `torch.load(...)` call change `map_location="cpu"` to `map_location=self.device`; after `self.head.eval()` add `self.head.to(self.device)`; in the `easyocr.Reader(...)` call change `gpu=False,` to `gpu=self.device.startswith("cuda"),`.

3. In `_text_emb` replace the `get_text_features(...)` arguments with:

```python
                self.clip.get_text_features(
                    input_ids=enc["input_ids"].to(self.device),
                    attention_mask=enc["attention_mask"].to(self.device),
                ),
```

4. `_pixels`:

```python
    def _pixels(self, img):
        return self.proc(images=[img], return_tensors="pt")["pixel_values"].to(self.device)
```

5. In `_gradcam` change `cam = torch.relu((a * g.mean(0)).sum(-1)).numpy()` to `cam = torch.relu((a * g.mean(0)).sum(-1)).cpu().numpy()`.

In `apps/api/moderation_api/detectors/registry.py`, in the `clip` branch add `device=s.image_device,` to the `ImageClipDetector(...)` call.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_image_device.py tests/test_image_clip.py tests/test_detectors.py -q`
Expected: PASS (torch tests skip when torch is not installed in `apps/api/.venv`). Then `make test` — PASS.

- [ ] **Step 5: Spec notes**

In `docs/spec/11-infra-devops-observability.md` add the env row `` | `IMAGE_DEVICE` | `cpu` | `cpu` or `cuda` (GPU deployment of the image detector); `cuda` fails at start if CUDA is unavailable <!-- added during Phase 6 --> | ``.

In `docs/spec/07-image-detector.md`, `## Serving`, add: `<!-- added during Phase 6 --> IMAGE_DEVICE=cuda moves CLIP, the fusion head and easyocr to the GPU; build Dockerfile.image with --build-arg TORCH_INDEX=<CUDA wheel index matching the host driver>.` (names as code).

- [ ] **Step 6: Commit**

```bash
make fmt && make lint
git add apps/api/moderation_api/detectors/image_clip.py apps/api/moderation_api/detectors/registry.py apps/api/tests/test_image_device.py docs/spec/07-image-detector.md docs/spec/11-infra-devops-observability.md
git commit -m "feat(api): IMAGE_DEVICE setting for running the image detector on GPU"
```

### Task 12: `Dockerfile.image`, compose services and Prometheus config

**Files:**
- Create: `apps/api/Dockerfile.image`, `infra/prometheus/prometheus.yml`, `infra/prometheus/prometheus.space.yml`, `infra/hf-space-image/README.md`, `apps/api/tests/test_infra_files.py`
- Modify: `infra/docker-compose.yml`, `.github/workflows/deploy-api.yml`, `apps/api/pyproject.toml` (dev: `pyyaml`), `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Consumes: `moderation_api.detector_server:create_detector_app` (Task 9), `IMAGE_DEVICE` (Task 11).
- Produces: compose services `image-detector` (profile `image`, port 8001), `api-b` (profile `replicas`, port 8002), `prometheus` and `grafana` (profile `obs`; Grafana files arrive in Task 13); Prometheus job `api` scraping `api:8000` and `api-b:8000`; test helper constant `REPO` in `tests/test_infra_files.py`; deploy job `image-space`.

- [ ] **Step 1: Write the failing test**

In `apps/api/pyproject.toml` add `"pyyaml>=6"` to the `dev` extra and run `cd apps/api && .venv/Scripts/pip install -e ".[dev]"`.

`apps/api/tests/test_infra_files.py`:

```python
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
INFRA = REPO / "infra"


def _yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_compose_services_and_profiles():
    s = _yaml(INFRA / "docker-compose.yml")["services"]
    img = s["image-detector"]
    assert img["build"] == {"context": "../apps/api", "dockerfile": "Dockerfile.image"}
    assert img["ports"] == ["8001:8001"] and img["profiles"] == ["image"]
    assert s["api-b"]["profiles"] == ["replicas"] and s["api-b"]["ports"] == ["8002:8000"]
    assert s["api-b"]["environment"]["RATE_LIMIT_BACKEND"] == "${RATE_LIMIT_BACKEND:-postgres}"
    assert s["api-b"]["depends_on"]["api"] == {"condition": "service_healthy"}
    assert s["prometheus"]["image"] == "prom/prometheus"
    assert s["prometheus"]["ports"] == ["9090:9090"]
    assert s["grafana"]["image"] == "grafana/grafana" and s["grafana"]["ports"] == ["3001:3000"]
    for name in ("prometheus", "grafana"):
        assert s[name]["profiles"] == ["obs"]
    for name in ("db", "api", "console"):
        assert "profiles" not in s[name]
    keys = {"RATE_LIMIT_BACKEND", "IMAGE_DETECTOR_URL", "DETECTOR_SHARED_TOKEN", "REQUIRE_DETECTORS"}
    assert keys <= set(s["api"]["environment"])


def test_prometheus_scrapes_both_replicas():
    (job,) = [j for j in _yaml(INFRA / "prometheus" / "prometheus.yml")["scrape_configs"] if j["job_name"] == "api"]
    assert job["metrics_path"] == "/metrics"
    assert job["static_configs"][0]["targets"] == ["api:8000", "api-b:8000"]


def test_dockerfile_image_serves_detector():
    text = (REPO / "apps" / "api" / "Dockerfile.image").read_text(encoding="utf-8")
    assert "ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu" in text
    assert "--factory moderation_api.detector_server:create_detector_app" in text and "--port 8001" in text
    assert "EXPOSE 8001" in text and '".[image]"' in text


def test_deploy_workflow_has_image_space_job():
    job = _yaml(REPO / ".github" / "workflows" / "deploy-api.yml")["jobs"]["image-space"]
    assert "HF_IMAGE_SPACE" in job["if"]
    assert any("Dockerfile.image" in step.get("run", "") for step in job["steps"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_infra_files.py -q`
Expected: FAIL — `KeyError: 'image-detector'` and missing files.

- [ ] **Step 3: `Dockerfile.image`**

`apps/api/Dockerfile.image`:

```dockerfile
# Image detector service (spec 07 Serving, spec 11 image-detector): easyocr + CLIP + fusion head
# behind moderation_api.detector_server on port 8001. The API reaches it via IMAGE_DETECTOR_URL.
# CPU by default. For a GPU host pass --build-arg TORCH_INDEX=<CUDA wheel index for its driver>
# and run with IMAGE_DEVICE=cuda.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN useradd -m -u 1000 appuser \
 && apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
COPY moderation_api ./moderation_api
COPY scripts ./scripts
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV EASYOCR_MODULE_PATH=/app/models/easyocr IMAGE_DETECTOR=clip
RUN pip install --extra-index-url "$TORCH_INDEX" ".[image]" \
 && python -c "import easyocr; easyocr.Reader(['ur','en'], gpu=False, model_storage_directory='/app/models/easyocr')" \
 && mkdir -p /app/artifacts && chown -R appuser /app/artifacts /app/models
USER appuser
EXPOSE 8001
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8001/health').status==200 else 1)"
CMD ["sh", "-c", "python scripts/fetch_artifacts.py && uvicorn --factory moderation_api.detector_server:create_detector_app --host 0.0.0.0 --port 8001 --no-access-log"]
```

- [ ] **Step 4: Compose**

Replace `infra/docker-compose.yml` with (db and console are unchanged):

```yaml
# Profiles: default = db, api, console. "image" adds the image-detector container, "replicas" a
# second API process (use RATE_LIMIT_BACKEND=postgres), "obs" Prometheus + Grafana.
services:
  db:
    image: postgres:16-alpine
    environment:
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: moderation
    ports: ["5432:5432"]
    volumes: ["pgdata:/var/lib/postgresql/data"]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 5s
      timeout: 3s
      retries: 10
  api:
    build: ../apps/api
    environment:
      DATABASE_URL: postgresql+psycopg://postgres:postgres@db:5432/moderation
      TEXT_DETECTOR: ${TEXT_DETECTOR:-stub}
      TEXT_MODEL_PATH: /artifacts/text
      ENV: dev
      RATE_LIMIT_BACKEND: ${RATE_LIMIT_BACKEND:-memory}
      IMAGE_DETECTOR_URL: ${IMAGE_DETECTOR_URL:-}
      DETECTOR_SHARED_TOKEN: ${DETECTOR_SHARED_TOKEN:-}
      REQUIRE_DETECTORS: ${REQUIRE_DETECTORS:-text}
    volumes: ["../artifacts:/artifacts:ro"]
    ports: ["8000:8000"]
    depends_on:
      db: { condition: service_healthy }
  api-b:
    # Second API replica: same image and database; shares the Postgres rate limiter.
    build: ../apps/api
    profiles: [replicas]
    environment:
      DATABASE_URL: postgresql+psycopg://postgres:postgres@db:5432/moderation
      TEXT_DETECTOR: ${TEXT_DETECTOR:-stub}
      TEXT_MODEL_PATH: /artifacts/text
      ENV: dev
      RATE_LIMIT_BACKEND: ${RATE_LIMIT_BACKEND:-postgres}
      IMAGE_DETECTOR_URL: ${IMAGE_DETECTOR_URL:-}
      DETECTOR_SHARED_TOKEN: ${DETECTOR_SHARED_TOKEN:-}
      REQUIRE_DETECTORS: ${REQUIRE_DETECTORS:-text}
    volumes: ["../artifacts:/artifacts:ro"]
    ports: ["8002:8000"]
    depends_on:
      db: { condition: service_healthy }
      api: { condition: service_healthy } # api runs the migrations first
  image-detector:
    build: { context: ../apps/api, dockerfile: Dockerfile.image }
    profiles: [image]
    environment:
      TEXT_DETECTOR: ${TEXT_DETECTOR:-stub}
      TEXT_MODEL_PATH: /artifacts/text
      IMAGE_DETECTOR: ${IMAGE_DETECTOR:-clip}
      IMAGE_MODEL_PATH: /artifacts/image
      IMAGE_DEVICE: ${IMAGE_DEVICE:-cpu}
      DETECTOR_SHARED_TOKEN: ${DETECTOR_SHARED_TOKEN:-}
      ENV: dev
    volumes: ["../artifacts:/artifacts:ro"]
    ports: ["8001:8001"]
  console:
    build:
      context: ../apps/console
      args:
        NEXT_PUBLIC_API_BASE_URL: ${NEXT_PUBLIC_API_BASE_URL:-http://localhost:8000}
        NEXT_PUBLIC_SUPABASE_URL: ${NEXT_PUBLIC_SUPABASE_URL:-}
        NEXT_PUBLIC_SUPABASE_ANON_KEY: ${NEXT_PUBLIC_SUPABASE_ANON_KEY:-}
    ports: ["3000:3000"]
    depends_on: [api]
  prometheus:
    image: prom/prometheus
    profiles: [obs]
    command:
      - --config.file=/etc/prometheus/prometheus.yml
      - --storage.tsdb.path=/prometheus
      - --storage.tsdb.retention.time=15d # the drift alert compares with a 7-day window
    ports: ["9090:9090"]
    volumes:
      - ./prometheus/${PROMETHEUS_CONFIG:-prometheus.yml}:/etc/prometheus/prometheus.yml:ro
      - promdata:/prometheus
  grafana:
    image: grafana/grafana
    profiles: [obs]
    environment:
      GF_SECURITY_ADMIN_PASSWORD: ${GRAFANA_ADMIN_PASSWORD:-admin}
      GRAFANA_DB_HOST: ${GRAFANA_DB_HOST:-db:5432}
      GRAFANA_DB_NAME: ${GRAFANA_DB_NAME:-moderation}
      GRAFANA_DB_USER: ${GRAFANA_DB_USER:-postgres}
      GRAFANA_DB_PASSWORD: ${GRAFANA_DB_PASSWORD:-postgres}
      GRAFANA_DB_SSLMODE: ${GRAFANA_DB_SSLMODE:-disable}
    ports: ["3001:3000"]
    volumes:
      - ./grafana/provisioning:/etc/grafana/provisioning:ro
      - ./grafana/moderation.json:/var/lib/grafana/dashboards/moderation.json:ro
    depends_on: [prometheus]
volumes:
  pgdata:
  promdata:
```

- [ ] **Step 5: Prometheus configs and the image Space README**

`infra/prometheus/prometheus.yml`:

```yaml
# Local scrape config (compose profile "obs"). Each API replica exposes its own /metrics.
global:
  scrape_interval: 15s
  evaluation_interval: 15s
scrape_configs:
  - job_name: api
    metrics_path: /metrics
    static_configs:
      - targets: ["api:8000", "api-b:8000"]
```

`infra/prometheus/prometheus.space.yml`:

```yaml
# Scrapes the deployed API Space instead of local containers. Copy, replace the placeholder with
# the Space host, and start with PROMETHEUS_CONFIG=prometheus.space.yml (see docs/deploy.md).
global:
  scrape_interval: 30s
  evaluation_interval: 30s
scrape_configs:
  - job_name: api
    scheme: https
    metrics_path: /metrics
    static_configs:
      - targets: ["<owner>-<space-name>.hf.space"]
```

`infra/hf-space-image/README.md`:

```markdown
---
title: Moderation image detector
emoji: 🖼️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8001
pinned: false
---

Image/meme detector (OCR + CLIP fusion) for the moderation API. It is called by the API through `IMAGE_DETECTOR_URL` with `DETECTOR_SHARED_TOKEN`; it is not a public API.

This Space is deployed from `apps/api` (`Dockerfile.image`) by `.github/workflows/deploy-api.yml`; do not edit it here. See `docs/deploy.md` in the source repository.
```

- [ ] **Step 6: Deploy job for the image Space**

In `.github/workflows/deploy-api.yml` add a second job after `space`:

```yaml
  image-space:
    # Image detector Space (Dockerfile.image); only when the repository variable is set.
    if: (github.event_name == 'workflow_dispatch' || github.event.workflow_run.conclusion == 'success') && vars.HF_IMAGE_SPACE != ''
    runs-on: ubuntu-latest
    env:
      HF_IMAGE_SPACE: ${{ vars.HF_IMAGE_SPACE }} # e.g. <owner>/<image-space-name>
    steps:
      - uses: actions/checkout@v4
        with: { ref: "${{ github.event.workflow_run.head_sha || github.sha }}" }
      - name: assemble Space repo from apps/api with Dockerfile.image
        run: |
          mkdir space
          cp -r apps/api/. space/
          rm -rf space/tests space/.venv
          mv space/Dockerfile.image space/Dockerfile
          cp infra/hf-space-image/README.md space/README.md
      - name: push to the Space
        env: { HF_TOKEN: "${{ secrets.HF_TOKEN }}" }
        run: |
          cd space
          git init -q -b main
          git config user.email "ci@users.noreply.github.com"
          git config user.name "deploy-api"
          git add -A
          git commit -q -m "deploy ${GITHUB_SHA::7}"
          git push --force "https://user:${HF_TOKEN}@huggingface.co/spaces/${HF_IMAGE_SPACE}" main
```

- [ ] **Step 7: Run tests and validate compose**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_infra_files.py -q`
Expected: PASS (4 tests).

If Docker is available: `docker compose -f infra/docker-compose.yml --profile image --profile replicas --profile obs config -q` — exits 0 (compose may warn that `infra/grafana/...` does not exist yet; Task 13 adds it). Building `Dockerfile.image` downloads torch (several GB); it is optional here and is done by the owner in 17.3/17.6.

- [ ] **Step 8: Spec note**

In `docs/spec/11-infra-devops-observability.md`, under the compose table add:

```markdown
<!-- added during Phase 6 --> Compose profiles: plain `up` starts `db`, `api`, `console`; `--profile image` adds `image-detector`; `--profile replicas` adds `api-b` (second API replica on port 8002, depends on a healthy `api` so migrations run once; set `RATE_LIMIT_BACKEND=postgres`); `--profile obs` adds `prometheus` (config `infra/prometheus/prometheus.yml`, or `PROMETHEUS_CONFIG=prometheus.space.yml` to scrape the Space; 15-day retention) and `grafana` (provisioning in `infra/grafana/provisioning/`). `Dockerfile.image` takes `ARG TORCH_INDEX` (CPU wheel index by default).
```

- [ ] **Step 9: Commit**

```bash
make fmt && make lint
git add apps/api/Dockerfile.image apps/api/pyproject.toml apps/api/tests/test_infra_files.py infra/docker-compose.yml infra/prometheus infra/hf-space-image .github/workflows/deploy-api.yml docs/spec/11-infra-devops-observability.md
git commit -m "feat(infra): image-detector container, second API replica, Prometheus service"
```

---

## Track D — Dashboards, alerts and the end-to-end proof

### Task 13: Grafana dashboard, alert rules and provisioning

**Files:**
- Create: `infra/grafana/moderation.json`, `infra/grafana/provisioning/datasources/datasources.yml`, `infra/grafana/provisioning/dashboards/dashboards.yml`, `infra/grafana/provisioning/alerting/rules.yml`, `apps/api/tests/test_grafana_files.py`
- Modify: `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Consumes: metric names from Tasks 1, 2, 4; `metrics_history` (Task 5); compose `grafana` service env `GRAFANA_DB_*` (Task 12); `REPO`, `_yaml` from `tests/test_infra_files.py`.
- Produces: dashboard uid `moderation`; datasource uids `prometheus` and `moderation-db`; alert rule uids `moderation-text-p95`, `moderation-error-rate`, `moderation-neutral-drift` (used by Task 14's smoke script).

- [ ] **Step 1: Write the failing test**

`apps/api/tests/test_grafana_files.py`:

```python
import json
import re

from tests.test_infra_files import REPO, _yaml

GRAFANA = REPO / "infra" / "grafana"
METRIC = re.compile(r"[a-z_]+_(?:total|bucket|depth|ratio|count|inprogress|seconds)\b")


def _dashboard() -> dict:
    return json.loads((GRAFANA / "moderation.json").read_text(encoding="utf-8"))


def _rules() -> dict:
    groups = _yaml(GRAFANA / "provisioning" / "alerting" / "rules.yml")["groups"]
    return {r["uid"]: r for g in groups for r in g["rules"]}


def _expr(rule) -> str:
    return next(d["model"]["expr"] for d in rule["data"] if d["refId"] == "A")


def _threshold(rule) -> dict:
    c = next(d for d in rule["data"] if d["model"].get("type") == "threshold")
    return c["model"]["conditions"][0]["evaluator"]


def test_dashboard_has_the_spec_panels():
    d = _dashboard()
    assert d["uid"] == "moderation"
    titles = [p["title"] for p in d["panels"]]
    for needle in (
        "Requests per second",
        "p50 / p95 / p99",
        "Error rate",
        "Label distribution",
        "Review queue depth",
        "Shadow agreement",
        "Drift",
    ):
        assert any(needle in t for t in titles), needle
    ids = [p["id"] for p in d["panels"]]
    assert len(ids) == len(set(ids))


def test_alert_rules_match_spec():
    rules = _rules()
    lat = rules["moderation-text-p95"]
    assert lat["for"] == "10m" and _threshold(lat) == {"type": "gt", "params": [0.5]}
    assert 'handler="/v1/moderate/text"' in _expr(lat) and "0.95" in _expr(lat)
    err = rules["moderation-error-rate"]
    assert _threshold(err) == {"type": "gt", "params": [0.02]}
    assert 'status="5xx"' in _expr(err)
    drift = rules["moderation-neutral-drift"]
    assert _threshold(drift) == {"type": "gt", "params": [0.15]}
    for part in ('label="neutral"', "[7d]", "[1h]", "abs("):
        assert part in _expr(drift)
    for r in rules.values():
        assert r["condition"] == "C" and r["noDataState"] == "OK"


def test_datasource_uids_line_up():
    path = GRAFANA / "provisioning" / "datasources" / "datasources.yml"
    ds = {d["uid"]: d for d in _yaml(path)["datasources"]}
    assert ds["prometheus"]["url"] == "http://prometheus:9090"
    used = {p["datasource"]["uid"] for p in _dashboard()["panels"]}
    used |= {
        d["datasourceUid"]
        for r in _rules().values()
        for d in r["data"]
        if d["datasourceUid"] != "__expr__"
    }
    assert used <= set(ds)


def _exposed(text: str) -> set[str]:
    names = set()
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split(" ", 3)
            names.add(name)
            if kind == "histogram":
                names |= {f"{name}_bucket", f"{name}_count", f"{name}_sum"}
    return names


def test_every_queried_metric_is_exposed(client, auth):
    client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth)
    exposed = _exposed(client.get("/metrics").text)
    exprs = [t["expr"] for p in _dashboard()["panels"] for t in p["targets"] if "expr" in t]
    exprs += [_expr(r) for r in _rules().values()]
    used = {m for e in exprs for m in METRIC.findall(e)}
    assert used and used <= exposed, used - exposed
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_grafana_files.py -q`
Expected: FAIL — `FileNotFoundError: ... infra/grafana/moderation.json`.

- [ ] **Step 3: Provisioning files**

`infra/grafana/provisioning/datasources/datasources.yml`:

```yaml
# Local defaults point at the compose services; for a hosted setup set GRAFANA_DB_* to a
# read-only role (docs/deploy.md). Grafana expands $VARS from its environment.
apiVersion: 1
datasources:
  - name: Prometheus
    uid: prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
  - name: Moderation DB
    uid: moderation-db
    # Older Grafana versions call this plugin "postgres"; use that id if provisioning rejects it.
    type: grafana-postgresql-datasource
    access: proxy
    url: $GRAFANA_DB_HOST
    user: $GRAFANA_DB_USER
    jsonData:
      database: $GRAFANA_DB_NAME
      sslmode: $GRAFANA_DB_SSLMODE
    secureJsonData:
      password: $GRAFANA_DB_PASSWORD
```

`infra/grafana/provisioning/dashboards/dashboards.yml`:

```yaml
apiVersion: 1
providers:
  - name: moderation
    folder: Moderation
    type: file
    disableDeletion: true
    options:
      path: /var/lib/grafana/dashboards
```

`infra/grafana/provisioning/alerting/rules.yml`:

```yaml
# Alert rules from spec 11. Contact points are configured by the owner (docs/deploy.md).
# DECISION: error rate = share of 5xx over 5 min, for 5 min; drift = |neutral share over 1 h -
# neutral share over 7 d| > 0.15 (7-day mean weighted by request count), for 30 min. No data is
# OK: no traffic is not an incident.
apiVersion: 1
groups:
  - orgId: 1
    name: moderation
    folder: Moderation
    interval: 1m
    rules:
      - uid: moderation-text-p95
        title: Text p95 latency above 500 ms
        condition: C
        for: 10m
        noDataState: OK
        execErrState: Error
        labels: { severity: warning }
        annotations:
          summary: p95 latency of POST /v1/moderate/text has been above 500 ms for 10 minutes.
        data:
          - refId: A
            relativeTimeRange: { from: 600, to: 0 }
            datasourceUid: prometheus
            model:
              refId: A
              instant: true
              expr: 'histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{handler="/v1/moderate/text"}[5m])))'
          - refId: B
            datasourceUid: __expr__
            model:
              refId: B
              type: reduce
              expression: A
              reducer: last
              datasource: { type: __expr__, uid: __expr__ }
          - refId: C
            datasourceUid: __expr__
            model:
              refId: C
              type: threshold
              expression: B
              datasource: { type: __expr__, uid: __expr__ }
              conditions:
                - evaluator: { type: gt, params: [0.5] }
      - uid: moderation-error-rate
        title: Error rate above 2 %
        condition: C
        for: 5m
        noDataState: OK
        execErrState: Error
        labels: { severity: critical }
        annotations:
          summary: More than 2 % of API responses were 5xx over the last 5 minutes.
        data:
          - refId: A
            relativeTimeRange: { from: 600, to: 0 }
            datasourceUid: prometheus
            model:
              refId: A
              instant: true
              expr: 'sum(rate(http_requests_total{status="5xx"}[5m])) / sum(rate(http_requests_total[5m]))'
          - refId: B
            datasourceUid: __expr__
            model:
              refId: B
              type: reduce
              expression: A
              reducer: last
              datasource: { type: __expr__, uid: __expr__ }
          - refId: C
            datasourceUid: __expr__
            model:
              refId: C
              type: threshold
              expression: B
              datasource: { type: __expr__, uid: __expr__ }
              conditions:
                - evaluator: { type: gt, params: [0.02] }
      - uid: moderation-neutral-drift
        title: Neutral share moved more than 15 points from its 7-day mean
        condition: C
        for: 30m
        noDataState: OK
        execErrState: Error
        labels: { severity: warning }
        annotations:
          summary: Label distribution drift (proxy for data drift); check the drift panel and recent traffic.
        data:
          - refId: A
            relativeTimeRange: { from: 3600, to: 0 }
            datasourceUid: prometheus
            model:
              refId: A
              instant: true
              expr: 'abs((sum(rate(moderation_label_total{label="neutral"}[1h])) / sum(rate(moderation_label_total[1h]))) - (sum(rate(moderation_label_total{label="neutral"}[7d])) / sum(rate(moderation_label_total[7d]))))'
          - refId: B
            datasourceUid: __expr__
            model:
              refId: B
              type: reduce
              expression: A
              reducer: last
              datasource: { type: __expr__, uid: __expr__ }
          - refId: C
            datasourceUid: __expr__
            model:
              refId: C
              type: threshold
              expression: B
              datasource: { type: __expr__, uid: __expr__ }
              conditions:
                - evaluator: { type: gt, params: [0.15] }
```

- [ ] **Step 4: Dashboard**

`infra/grafana/moderation.json`:

```json
{
  "uid": "moderation",
  "title": "Moderation API",
  "tags": ["moderation"],
  "timezone": "utc",
  "schemaVersion": 39,
  "version": 1,
  "refresh": "30s",
  "time": { "from": "now-6h", "to": "now" },
  "panels": [
    {
      "id": 1, "type": "timeseries", "title": "Requests per second by endpoint",
      "gridPos": { "x": 0, "y": 0, "w": 12, "h": 8 },
      "datasource": { "type": "prometheus", "uid": "prometheus" },
      "fieldConfig": { "defaults": { "unit": "reqps" }, "overrides": [] },
      "targets": [
        { "refId": "A", "expr": "sum by (handler) (rate(http_requests_total{handler=~\"/v1/.*\"}[5m]))", "legendFormat": "{{handler}}" }
      ]
    },
    {
      "id": 2, "type": "timeseries", "title": "Latency p50 / p95 / p99 by endpoint",
      "gridPos": { "x": 12, "y": 0, "w": 12, "h": 8 },
      "datasource": { "type": "prometheus", "uid": "prometheus" },
      "fieldConfig": { "defaults": { "unit": "s" }, "overrides": [] },
      "targets": [
        { "refId": "A", "expr": "histogram_quantile(0.5, sum by (le, handler) (rate(http_request_duration_seconds_bucket{handler=~\"/v1/moderate/.*\"}[5m])))", "legendFormat": "{{handler}} p50" },
        { "refId": "B", "expr": "histogram_quantile(0.95, sum by (le, handler) (rate(http_request_duration_seconds_bucket{handler=~\"/v1/moderate/.*\"}[5m])))", "legendFormat": "{{handler}} p95" },
        { "refId": "C", "expr": "histogram_quantile(0.99, sum by (le, handler) (rate(http_request_duration_seconds_bucket{handler=~\"/v1/moderate/.*\"}[5m])))", "legendFormat": "{{handler}} p99" }
      ]
    },
    {
      "id": 3, "type": "timeseries", "title": "Error rate (5xx share)",
      "gridPos": { "x": 0, "y": 8, "w": 8, "h": 8 },
      "datasource": { "type": "prometheus", "uid": "prometheus" },
      "fieldConfig": { "defaults": { "unit": "percentunit" }, "overrides": [] },
      "targets": [
        { "refId": "A", "expr": "sum(rate(http_requests_total{status=\"5xx\"}[5m])) / sum(rate(http_requests_total[5m]))", "legendFormat": "5xx share" }
      ]
    },
    {
      "id": 4, "type": "timeseries", "title": "Label distribution over time",
      "gridPos": { "x": 8, "y": 8, "w": 8, "h": 8 },
      "datasource": { "type": "prometheus", "uid": "prometheus" },
      "fieldConfig": { "defaults": { "unit": "percentunit", "custom": { "stacking": { "mode": "percent" } } }, "overrides": [] },
      "targets": [
        { "refId": "A", "expr": "sum by (label) (rate(moderation_label_total[1h]))", "legendFormat": "{{label}}" }
      ]
    },
    {
      "id": 5, "type": "timeseries", "title": "Neutral share: last hour vs 7-day mean",
      "gridPos": { "x": 16, "y": 8, "w": 8, "h": 8 },
      "datasource": { "type": "prometheus", "uid": "prometheus" },
      "fieldConfig": { "defaults": { "unit": "percentunit" }, "overrides": [] },
      "targets": [
        { "refId": "A", "expr": "sum(rate(moderation_label_total{label=\"neutral\"}[1h])) / sum(rate(moderation_label_total[1h]))", "legendFormat": "last hour" },
        { "refId": "B", "expr": "sum(rate(moderation_label_total{label=\"neutral\"}[7d])) / sum(rate(moderation_label_total[7d]))", "legendFormat": "7-day mean" }
      ]
    },
    {
      "id": 6, "type": "stat", "title": "Review queue depth",
      "gridPos": { "x": 0, "y": 16, "w": 6, "h": 6 },
      "datasource": { "type": "prometheus", "uid": "prometheus" },
      "fieldConfig": { "defaults": { "unit": "none" }, "overrides": [] },
      "targets": [ { "refId": "A", "expr": "max(review_queue_depth)", "legendFormat": "pending" } ]
    },
    {
      "id": 7, "type": "timeseries", "title": "Shadow agreement",
      "gridPos": { "x": 6, "y": 16, "w": 6, "h": 6 },
      "datasource": { "type": "prometheus", "uid": "prometheus" },
      "fieldConfig": { "defaults": { "unit": "percentunit", "min": 0, "max": 1 }, "overrides": [] },
      "targets": [
        { "refId": "A", "expr": "max by (model_version) (shadow_agreement_ratio)", "legendFormat": "{{model_version}}" },
        { "refId": "B", "expr": "max by (model_version) (shadow_predictions_count)", "legendFormat": "{{model_version}} n", "hide": true }
      ]
    },
    {
      "id": 8, "type": "timeseries", "title": "Detector latency p95",
      "gridPos": { "x": 12, "y": 16, "w": 6, "h": 6 },
      "datasource": { "type": "prometheus", "uid": "prometheus" },
      "fieldConfig": { "defaults": { "unit": "s" }, "overrides": [] },
      "targets": [
        { "refId": "A", "expr": "histogram_quantile(0.95, sum by (le, detector) (rate(detector_latency_seconds_bucket[5m])))", "legendFormat": "{{detector}}" }
      ]
    },
    {
      "id": 9, "type": "timeseries", "title": "Detector errors and rate-limited requests",
      "gridPos": { "x": 18, "y": 16, "w": 6, "h": 6 },
      "datasource": { "type": "prometheus", "uid": "prometheus" },
      "fieldConfig": { "defaults": { "unit": "reqps" }, "overrides": [] },
      "targets": [
        { "refId": "A", "expr": "sum by (detector) (rate(detector_errors_total[5m]))", "legendFormat": "{{detector}} errors" },
        { "refId": "B", "expr": "sum(rate(rate_limited_total[5m]))", "legendFormat": "429s" },
        { "refId": "C", "expr": "sum by (reason) (rate(review_items_created_total[1h]))", "legendFormat": "review items: {{reason}}" }
      ]
    },
    {
      "id": 10, "type": "timeseries", "title": "Drift: weekly macro-F1 on relabelled sample",
      "gridPos": { "x": 0, "y": 22, "w": 24, "h": 8 },
      "datasource": { "type": "grafana-postgresql-datasource", "uid": "moderation-db" },
      "fieldConfig": { "defaults": { "unit": "percentunit", "min": 0, "max": 1, "custom": { "drawStyle": "line", "showPoints": "always" } }, "overrides": [] },
      "targets": [
        { "refId": "A", "format": "time_series", "rawQuery": true, "editorMode": "code", "rawSql": "SELECT sample_date::timestamp AS \"time\", value AS \"macro-F1\", model_version AS metric FROM metrics_history WHERE detector = 'text' AND metric = 'drift_macro_f1' ORDER BY 1" }
      ]
    }
  ]
}
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_grafana_files.py tests/test_infra_files.py -q`
Expected: PASS. Then `make test` — PASS. (Grafana itself loads these files in Task 14's CI job; that is the check that the provisioning format is accepted.)

- [ ] **Step 6: Spec note**

In `docs/spec/11-infra-devops-observability.md`, under the alerts bullet add:

```markdown
  <!-- added during Phase 6 --> Files: `infra/grafana/moderation.json` (uid `moderation`), `infra/grafana/provisioning/{datasources,dashboards,alerting}/`. Alert rule uids `moderation-text-p95` (p95 of `http_request_duration_seconds{handler="/v1/moderate/text"}` over 5 min > 0.5 s for 10 min), `moderation-error-rate` (5xx share over 5 min > 0.02 for 5 min), `moderation-neutral-drift` (|neutral share 1 h − neutral share 7 d| > 0.15 for 30 min). No data = OK. The drift monitor series (`metrics_history`) is plotted on the dashboard through the `moderation-db` Postgres datasource until the Phase 7 `/evaluation` page exists.
```

- [ ] **Step 7: Commit**

```bash
make fmt && make lint
git add infra/grafana apps/api/tests/test_grafana_files.py docs/spec/11-infra-devops-observability.md
git commit -m "feat(infra): Grafana dashboard, alert rules and provisioning"
```

### Task 14: End-to-end ops check in CI (2 replicas, HttpDetector, Prometheus, Grafana)

**Files:**
- Create: `infra/scripts/ops_smoke.py`, `infra/docker-compose.ci.yml`, `apps/api/tests/test_ops_smoke.py`
- Modify: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: compose services (Task 12), Grafana uids (Task 13), CLI `create-key --rate-limit` (Task 6), detector server (Task 9).
- Produces: `infra/scripts/ops_smoke.py` (standard library only) with `tiny_png() -> bytes`, `shared_limit_problems(results: list[tuple[str, int]], limit: int) -> list[str]`, `check_health/check_image/check_shared_limit/check_metrics/check_prometheus/check_grafana(...) -> list[str]`, `main(argv) -> int`; CI job `ops`.

- [ ] **Step 1: Write the failing test**

`apps/api/tests/test_ops_smoke.py`:

```python
import importlib.util

from moderation_api.detectors.image_utils import sniff_image_type
from tests.test_infra_files import REPO, _yaml


def _load():
    path = REPO / "infra" / "scripts" / "ops_smoke.py"
    spec = importlib.util.spec_from_file_location("ops_smoke", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


smoke = _load()


def test_shared_bucket_passes():
    res = [("a", 200), ("b", 200), ("a", 200), ("b", 200), ("a", 200)]
    res += [("b", 429), ("a", 429), ("b", 429), ("a", 429), ("b", 429)]
    assert smoke.shared_limit_problems(res, 5) == []


def test_one_refill_is_tolerated():
    res = [(r, 200) for r in "ababab"] + [("a", 429), ("b", 429), ("a", 429), ("b", 429)]
    assert smoke.shared_limit_problems(res, 5) == []


def test_per_process_buckets_fail():
    res = [(r, 200) for r in "ababababab"]
    problems = smoke.shared_limit_problems(res, 5)
    assert any("limiter not shared" in p for p in problems)


def test_unexpected_status_fails():
    res = [("a", 500)] + [(r, 200) for r in "babab"] + [("a", 429), ("b", 429)]
    assert any("unexpected statuses [500]" in p for p in smoke.shared_limit_problems(res, 5))


def test_tiny_png_is_png():
    assert sniff_image_type(smoke.tiny_png()) == "png"


def test_ci_override_wires_two_replicas_and_remote_detector():
    s = _yaml(REPO / "infra" / "docker-compose.ci.yml")["services"]
    for name in ("api", "api-b"):
        env = s[name]["environment"]
        assert env["RATE_LIMIT_BACKEND"] == "postgres"
        assert env["IMAGE_DETECTOR_URL"] == "http://image-detector:8001"
        assert env["REQUIRE_DETECTORS"] == "text,image"
    assert s["image-detector"]["environment"]["IMAGE_DETECTOR"] == "stub"
    assert "moderation_api.detector_server:create_detector_app" in s["image-detector"]["command"]


def test_ci_runs_ops_job():
    job = _yaml(REPO / ".github" / "workflows" / "ci.yml")["jobs"]["ops"]
    assert "--profile replicas" in job["env"]["COMPOSE"]
    runs = " ".join(step.get("run", "") for step in job["steps"])
    assert "infra/scripts/ops_smoke.py" in runs and "--rate-limit 5" in runs
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_ops_smoke.py -q`
Expected: FAIL — `FileNotFoundError` for `infra/scripts/ops_smoke.py`.

- [ ] **Step 3: The smoke script**

`infra/scripts/ops_smoke.py`:

```python
"""End-to-end check of the Phase 6 stack (CI job `ops`; also runs against local compose).

Checks: both API replicas healthy with the image detector reachable over HTTP; an image request
answered by the remote detector; one rate-limit bucket shared by both replicas
(RATE_LIMIT_BACKEND=postgres); /metrics on both; optionally Prometheus scraping both replicas
and Grafana provisioned with the dashboard and the three alert rules. Standard library only.
"""

import argparse
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

ALERT_UIDS = {"moderation-text-p95", "moderation-error-rate", "moderation-neutral-drift"}


def tiny_png() -> bytes:
    """A valid 1x1 red PNG."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + kind + data + crc

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    pixels = zlib.compress(b"\x00\xff\x00\x00")
    body = chunk(b"IHDR", ihdr) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + body


def call(method, url, body=None, headers=None, timeout=20) -> tuple[int, bytes]:
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"content-type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return 0, str(e).encode()


def wait_for(check, timeout_s: float = 120, every_s: float = 3) -> list[str]:
    deadline = time.monotonic() + timeout_s
    while True:
        problems = check()
        if not problems or time.monotonic() >= deadline:
            return problems
        time.sleep(every_s)


def shared_limit_problems(results: list[tuple[str, int]], limit: int) -> list[str]:
    problems = []
    odd = sorted({s for _, s in results if s not in (200, 429)})
    if odd:
        problems.append(f"unexpected statuses {odd}")
    ok = sum(1 for _, s in results if s == 200)
    # One token can refill during the run (one every 60/limit seconds).
    if not limit <= ok <= limit + 1:
        problems.append(
            f"{ok} requests allowed for a {limit}/min key across replicas, expected {limit}: "
            "limiter not shared?"
        )
    replicas = {r for r, _ in results}
    blocked = {r for r, s in results if s == 429}
    if blocked != replicas:
        problems.append(f"429 seen on {sorted(blocked)} of {sorted(replicas)}")
    return problems


def check_health(apis: list[str]) -> list[str]:
    out = []
    for u in apis:
        s, b = call("GET", f"{u}/health")
        image = json.loads(b or b"{}").get("detectors", {}).get("image") if s == 200 else None
        if image != "ok":
            out.append(f"{u}/health: {s} {b[:200]!r}")
    return out


def check_image(api: str, key: str, expect_version: str) -> list[str]:
    body = {"image_base64": base64.b64encode(tiny_png()).decode(), "caption": "you stubhate"}
    s, b = call("POST", f"{api}/v1/moderate/image", body, {"Authorization": f"Bearer {key}"})
    if s != 200:
        return [f"image request: {s} {b[:300]!r}"]
    version = json.loads(b)["model_version"]
    if not version.startswith("image-") or (expect_version and version != expect_version):
        return [f"image model_version {version!r}"]
    return []


def check_shared_limit(apis: list[str], key: str, limit: int) -> list[str]:
    results = []
    for i in range(2 * limit):
        api = apis[i % len(apis)]
        auth = {"Authorization": f"Bearer {key}"}
        s, _ = call("POST", f"{api}/v1/moderate/text", {"text": "hello"}, auth)
        results.append((api, s))
    return shared_limit_problems(results, limit)


def check_metrics(apis: list[str]) -> list[str]:
    out = []
    for u in apis:
        s, b = call("GET", f"{u}/metrics")
        if s != 200 or b"moderation_label_total" not in b:
            out.append(f"{u}/metrics: {s}")
    return out


def check_prometheus(url: str) -> list[str]:
    s, b = call("GET", f"{url}/api/v1/targets")
    if s != 200:
        return [f"prometheus targets: {s}"]
    targets = [t for t in json.loads(b)["data"]["activeTargets"] if t["labels"].get("job") == "api"]
    down = [t["scrapeUrl"] for t in targets if t["health"] != "up"]
    if len(targets) < 2 or down:
        return [f"prometheus api targets: {len(targets)} found, down {down}"]
    return []


def check_grafana(url: str, auth: str) -> list[str]:
    h = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode()}
    out = []
    s, _ = call("GET", f"{url}/api/dashboards/uid/moderation", headers=h)
    if s != 200:
        out.append(f"grafana dashboard: {s}")
    s, b = call("GET", f"{url}/api/v1/provisioning/alert-rules", headers=h)
    uids = {r["uid"] for r in json.loads(b)} if s == 200 else set()
    if not ALERT_UIDS <= uids:
        out.append(f"grafana alert rules: {s} {sorted(uids)}")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--api", required=True)
    p.add_argument("--api-b", required=True)
    p.add_argument("--limit-key", required=True, help="API key with a small rate limit")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--image-key", required=True)
    p.add_argument("--expect-image-version", default="")
    p.add_argument("--prometheus", default="")
    p.add_argument("--grafana", default="")
    p.add_argument("--grafana-auth", default="admin:admin")
    a = p.parse_args(argv)
    apis = [a.api.rstrip("/"), a.api_b.rstrip("/")]
    problems = wait_for(lambda: check_health(apis))
    if not problems:
        problems += check_image(apis[0], a.image_key, a.expect_image_version)
        problems += check_shared_limit(apis, a.limit_key, a.limit)
        problems += check_metrics(apis)
    if a.prometheus:
        problems += wait_for(lambda: check_prometheus(a.prometheus.rstrip("/")))
    if a.grafana:
        problems += wait_for(lambda: check_grafana(a.grafana.rstrip("/"), a.grafana_auth))
    for line in problems:
        print("FAIL", line)
    print("ops smoke:", "FAILED" if problems else "ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
```

(The repo's ruff config lives in `apps/api` and `ml`, not here; keep this file within 100-character lines by hand.)

- [ ] **Step 4: Compose override for CI**

`infra/docker-compose.ci.yml`:

```yaml
# CI only: proves the Phase 6 wiring without model weights. The image detector runs the stub
# inside the light API image; both API replicas use the Postgres rate limiter and call the
# detector over HTTP.
services:
  image-detector:
    build: { context: ../apps/api, dockerfile: Dockerfile }
    command:
      ["uvicorn", "--factory", "moderation_api.detector_server:create_detector_app", "--host", "0.0.0.0", "--port", "8001"]
    environment:
      IMAGE_DETECTOR: stub
      TEXT_DETECTOR: stub
      DETECTOR_SHARED_TOKEN: ci-token
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8001/health').status==200 else 1)"]
      interval: 5s
      timeout: 3s
      retries: 20
  api:
    environment:
      RATE_LIMIT_BACKEND: postgres
      IMAGE_DETECTOR_URL: http://image-detector:8001
      DETECTOR_SHARED_TOKEN: ci-token
      REQUIRE_DETECTORS: "text,image"
    depends_on:
      image-detector: { condition: service_healthy }
  api-b:
    environment:
      RATE_LIMIT_BACKEND: postgres
      IMAGE_DETECTOR_URL: http://image-detector:8001
      DETECTOR_SHARED_TOKEN: ci-token
      REQUIRE_DETECTORS: "text,image"
```

- [ ] **Step 5: CI job**

In `.github/workflows/ci.yml` add a job after `docker`:

```yaml
  ops:
    # Phase 6 exit proof: two API replicas sharing the Postgres rate limiter, the image detector
    # in its own container behind HttpDetector, Prometheus scraping, Grafana provisioning.
    runs-on: ubuntu-latest
    needs: api
    env:
      COMPOSE: docker compose -f infra/docker-compose.yml -f infra/docker-compose.ci.yml --profile image --profile replicas --profile obs
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: $COMPOSE up -d --build db image-detector api api-b prometheus grafana
      - name: wait for both replicas
        run: |
          for port in 8000 8002; do
            for i in $(seq 1 60); do curl -sf localhost:$port/health && break; sleep 2; done
            curl -sf localhost:$port/health
          done
      - name: create keys
        run: |
          $COMPOSE exec -T api python -m moderation_api.cli create-user --id u_ci --email ci@example.com
          echo "LIMIT_KEY=$($COMPOSE exec -T api python -m moderation_api.cli create-key --user-id u_ci --name limit --rate-limit 5 | tail -n 1)" >> "$GITHUB_ENV"
          echo "IMAGE_KEY=$($COMPOSE exec -T api python -m moderation_api.cli create-key --user-id u_ci --name image | tail -n 1)" >> "$GITHUB_ENV"
      - name: ops smoke
        run: >-
          python infra/scripts/ops_smoke.py --api http://localhost:8000 --api-b http://localhost:8002
          --limit-key "$LIMIT_KEY" --limit 5 --image-key "$IMAGE_KEY"
          --expect-image-version image-stub-0.0.1
          --prometheus http://localhost:9090 --grafana http://localhost:3001 --grafana-auth admin:admin
      - run: $COMPOSE logs
        if: failure()
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_ops_smoke.py -q`
Expected: PASS (7 tests). Then `make test` — PASS.

If Docker is available locally, run the same stack once (the CI job runs it on every push):

```bash
export COMPOSE="docker compose -f infra/docker-compose.yml -f infra/docker-compose.ci.yml --profile image --profile replicas --profile obs"
$COMPOSE up -d --build db image-detector api api-b prometheus grafana
$COMPOSE exec -T api python -m moderation_api.cli create-user --id u_ci --email ci@example.com
LIMIT_KEY=$($COMPOSE exec -T api python -m moderation_api.cli create-key --user-id u_ci --name limit --rate-limit 5 | tail -n 1)
IMAGE_KEY=$($COMPOSE exec -T api python -m moderation_api.cli create-key --user-id u_ci --name image | tail -n 1)
apps/api/.venv/Scripts/python infra/scripts/ops_smoke.py --api http://localhost:8000 --api-b http://localhost:8002 --limit-key "$LIMIT_KEY" --limit 5 --image-key "$IMAGE_KEY" --expect-image-version image-stub-0.0.1 --prometheus http://localhost:9090 --grafana http://localhost:3001
$COMPOSE down -v
```

Expected: `ops smoke: ok`. If Grafana rejects the datasource type, change `type:` to `postgres` in `datasources.yml` and in the dashboard's drift panel, and note it in the commit message.

- [ ] **Step 7: Commit**

```bash
make fmt && make lint
git add infra/scripts/ops_smoke.py infra/docker-compose.ci.yml apps/api/tests/test_ops_smoke.py .github/workflows/ci.yml
git commit -m "ci: ops job proving shared rate limit, remote image detector and monitoring"
```

After pushing the branch, check that the `ops` job is green on GitHub (`gh run list --branch phase6-ops`, `gh run view <id> --log-failed`). Fix and push until it passes.

---

## Track E — Drift monitor

### Task 15: `drift.py` — sample, record, history

**Files:**
- Create: `ml/moderation_ml/eval/drift.py`, `ml/tests/test_drift.py`
- Modify: `Makefile`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Consumes: API ORM models `RequestRecord`, `ModelVersion`, `MetricsHistory` (Task 5; the API package is installed `--no-deps` in the ml env); `moderation_ml.eval.evaluate._block(y, p) -> dict` (keys `macro_f1, accuracy, per_class, n`).
- Produces: `METRIC = "drift_macro_f1"`; `DriftItem(request_id, language, text, model_label)`; `sample_requests(db, *, now: datetime, n=100, days=7, detector="text", model_version=None) -> tuple[str, list[DriftItem]]`; `write_sample(out_dir, *, version, detector, sample_date, items) -> None` (files `to_label.csv`, `predictions.jsonl`, `meta.json`); `read_labelled(out_dir) -> tuple[dict, list[tuple[str, str, str]]]` (meta, `(gold, predicted, language)`); `score_pairs(pairs) -> dict`; `record_score(db, *, meta, scores) -> MetricsHistory`; `history_table(db, detector="text") -> str`; CLI `python -m moderation_ml.eval.drift {sample,record,history}`.

- [ ] **Step 1: Write the failing test**

`ml/tests/test_drift.py`:

```python
import csv
import json
from datetime import UTC, datetime, timedelta

import pytest
from moderation_api.db.base import Base
from moderation_api.db.models import MetricsHistory, ModelVersion, RequestRecord
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from moderation_ml.eval.drift import (
    history_table,
    main,
    read_labelled,
    record_score,
    sample_requests,
    score_pairs,
    write_sample,
)

NOW = datetime(2026, 12, 17, 12, tzinfo=UTC)


def _req(rid, *, label="hate", text="t", version="v1", endpoint="text", age_days=1):
    return RequestRecord(
        id=rid, api_key_id="key_x", endpoint=endpoint, model_version=version,
        language_requested="auto", language_detected="en", label=label,
        scores={}, confidence=0.9, target_groups=[], policy_category="p", severity="s",
        recommended_action="a", needs_review=False, explanation={}, input_hash="h",
        input_text=text, latency_ms=1, created_at=NOW - timedelta(days=age_days),
    )


@pytest.fixture
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'd.sqlite').as_posix()}")
    Base.metadata.create_all(eng)
    with Session(eng) as db:
        db.add(ModelVersion(id="mv_1", detector="text", version="v1", artifact_uri="x", status="active"))
        for i, label in enumerate(["hate", "neutral", "offensive", "neutral", "harassment"]):
            db.add(_req(f"req_{i}", label=label, text=f"text {i}"))
        db.add(_req("req_old", age_days=8))
        db.add(_req("req_notext", text=None))
        db.add(_req("req_img", endpoint="image"))
        db.add(_req("req_v0", version="v0"))
        db.commit()
    return eng


def test_sample_takes_recent_text_requests_of_the_active_version(engine):
    with Session(engine) as db:
        version, items = sample_requests(db, now=NOW, n=100)
        assert version == "v1"
        assert sorted(i.request_id for i in items) == [f"req_{i}" for i in range(5)]
        _, three = sample_requests(db, now=NOW, n=3)
        assert len(three) == 3
        assert sample_requests(db, now=NOW, n=3)[1] == three  # seeded by the date


def test_no_active_version_needs_override(engine):
    with Session(engine) as db:
        db.query(ModelVersion).delete()
        db.commit()
        with pytest.raises(LookupError):
            sample_requests(db, now=NOW)
        assert sample_requests(db, now=NOW, model_version="v0")[0] == "v0"


def _fill(out_dir, gold: dict):
    path = out_dir / "to_label.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert "model_label" not in rows[0]  # blind relabelling
    for r in rows:
        r["gold_label"] = gold[r["request_id"]]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_write_label_score_record(engine, tmp_path):
    out = tmp_path / "2026-12-17"
    with Session(engine) as db:
        version, items = sample_requests(db, now=NOW)
    write_sample(out, version=version, detector="text", sample_date=NOW.date(), items=items)
    gold = {"req_0": "hate", "req_1": "neutral", "req_2": "neutral", "req_3": "neutral", "req_4": "skip"}
    _fill(out, gold)
    meta, pairs = read_labelled(out)
    assert meta["model_version"] == "v1" and len(pairs) == 4
    scores = score_pairs(pairs)
    assert scores["n"] == 4 and scores["accuracy"] == 0.75
    with Session(engine) as db:
        record_score(db, meta=meta, scores=scores)
        record_score(db, meta=meta, scores=scores)  # re-recording replaces
        rows = db.query(MetricsHistory).all()
        assert len(rows) == 1 and rows[0].metric == "drift_macro_f1"
        assert rows[0].value == pytest.approx(scores["macro_f1"]) and rows[0].n == 4
        assert "| 2026-12-17 | v1 | 4 |" in history_table(db)


def test_unlabelled_rows_are_rejected(engine, tmp_path):
    out = tmp_path / "s"
    with Session(engine) as db:
        version, items = sample_requests(db, now=NOW)
    write_sample(out, version=version, detector="text", sample_date=NOW.date(), items=items)
    with pytest.raises(ValueError, match="gold_label"):
        read_labelled(out)


def test_cli_sample_and_history(engine, tmp_path, capsys):
    main(["sample", "--out-root", str(tmp_path), "--date", "2026-12-17"], engine=engine, now=NOW)
    assert (tmp_path / "2026-12-17" / "to_label.csv").exists()
    meta = json.loads((tmp_path / "2026-12-17" / "meta.json").read_text())
    assert meta["n"] == 5 and meta["sample_date"] == "2026-12-17"
    main(["history"], engine=engine)
    assert "drift_macro_f1" in capsys.readouterr().out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_drift.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'moderation_ml.eval.drift'`.

- [ ] **Step 3: Implement**

`ml/moderation_ml/eval/drift.py`:

```python
"""Weekly drift monitor (spec 11).

  sample   draw up to N recent text requests with stored input, served by the active text
           version, into data/drift/<date>/: to_label.csv (for annotators, no model label),
           predictions.jsonl (model labels, kept apart) and meta.json
  record   read the labelled CSV, compute macro-F1 of the served labels against the gold
           labels, upsert one metrics_history row
  history  print the drift series as a markdown table

Raw text only ever lands in data/ (git-ignored). Needs DATABASE_URL. Weekly, manual trigger.
"""

import argparse
import csv
import json
import os
import random
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from moderation_api.db.models import MetricsHistory, ModelVersion, RequestRecord
from moderation_api.detectors.base import LABELS
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import Session

from moderation_ml.eval.evaluate import _block

METRIC = "drift_macro_f1"
SKIP = "skip"


@dataclass
class DriftItem:
    request_id: str
    language: str
    text: str
    model_label: str


def active_version(db: Session, detector: str) -> str | None:
    return db.scalar(
        select(ModelVersion.version).where(
            ModelVersion.detector == detector, ModelVersion.status == "active"
        )
    )


def sample_requests(
    db: Session,
    *,
    now: datetime,
    n: int = 100,
    days: int = 7,
    detector: str = "text",
    model_version: str | None = None,
) -> tuple[str, list[DriftItem]]:
    version = model_version or active_version(db, detector)
    if version is None:
        raise LookupError(f"no active {detector} version; pass --model-version")
    # DECISION: text only; image inputs are never stored, so they cannot be relabelled.
    rows = db.execute(
        select(
            RequestRecord.id,
            RequestRecord.language_detected,
            RequestRecord.input_text,
            RequestRecord.label,
        )
        .where(
            RequestRecord.endpoint == detector,
            RequestRecord.model_version == version,
            RequestRecord.input_text.is_not(None),
            RequestRecord.created_at >= now - timedelta(days=days),
        )
        .order_by(RequestRecord.id)
    ).all()
    rng = random.Random(int(now.strftime("%Y%m%d")))
    picked = sorted(rng.sample(list(rows), min(n, len(rows))), key=lambda r: r[0])
    return version, [DriftItem(rid, lang, text, label) for rid, lang, text, label in picked]


def write_sample(
    out_dir: Path, *, version: str, detector: str, sample_date: date, items: list[DriftItem]
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "to_label.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["request_id", "language", "text", "gold_label"])
        for it in items:
            w.writerow([it.request_id, it.language, it.text, ""])
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            row = {
                "request_id": it.request_id,
                "language": it.language,
                "model_label": it.model_label,
            }
            f.write(json.dumps(row) + "\n")
    meta = {
        "detector": detector,
        "model_version": version,
        "sample_date": sample_date.isoformat(),
        "n": len(items),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_labelled(out_dir: Path) -> tuple[dict, list[tuple[str, str, str]]]:
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    lines = (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    preds = {r["request_id"]: r for r in map(json.loads, filter(None, lines))}
    pairs: list[tuple[str, str, str]] = []
    problems: list[str] = []
    with open(out_dir / "to_label.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gold = (row.get("gold_label") or "").strip()
            if gold == SKIP:
                continue
            p = preds.get(row["request_id"])
            if gold not in LABELS or p is None:
                problems.append(f"{row['request_id']}: gold_label {gold!r}")
                continue
            pairs.append((gold, p["model_label"], p["language"]))
    if problems:
        raise ValueError("rows without a valid gold_label:\n" + "\n".join(problems[:20]))
    if not pairs:
        raise ValueError("no labelled rows (every gold_label is skip)")
    return meta, pairs


def score_pairs(pairs: list[tuple[str, str, str]]) -> dict:
    # Same macro-F1 definition as the offline metrics (labels present in gold or predictions).
    out = _block([g for g, _, _ in pairs], [p for _, p, _ in pairs])
    langs = sorted({lang for _, _, lang in pairs})
    out["per_language"] = {
        lang: _block([g for g, _, x in pairs if x == lang], [p for _, p, x in pairs if x == lang])[
            "macro_f1"
        ]
        for lang in langs
    }
    return out


def record_score(db: Session, *, meta: dict, scores: dict) -> MetricsHistory:
    day = date.fromisoformat(meta["sample_date"])
    db.execute(
        delete(MetricsHistory).where(
            MetricsHistory.detector == meta["detector"],
            MetricsHistory.metric == METRIC,
            MetricsHistory.model_version == meta["model_version"],
            MetricsHistory.sample_date == day,
        )
    )
    row = MetricsHistory(
        id=f"mh_{uuid.uuid4().hex}",
        detector=meta["detector"],
        model_version=meta["model_version"],
        metric=METRIC,
        value=scores["macro_f1"],
        n=scores["n"],
        sample_date=day,
        detail={k: v for k, v in scores.items() if k not in ("macro_f1", "n")},
    )
    db.add(row)
    db.commit()
    return row


def history_table(db: Session, detector: str = "text") -> str:
    rows = db.scalars(
        select(MetricsHistory)
        .where(MetricsHistory.detector == detector, MetricsHistory.metric == METRIC)
        .order_by(MetricsHistory.sample_date)
    ).all()
    out = [
        f"{METRIC} ({detector}), {len(rows)} samples",
        "",
        "| sample_date | model_version | n | macro_f1 |",
        "| --- | --- | --- | --- |",
    ]
    out += [f"| {r.sample_date} | {r.model_version} | {r.n} | {r.value:.4f} |" for r in rows]
    return "\n".join(out)


def _engine():
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("set DATABASE_URL")
    for plain in ("postgresql://", "postgres://"):
        if url.startswith(plain):  # only psycopg 3 is installed
            url = "postgresql+psycopg://" + url[len(plain) :]
    return create_engine(url)


def main(argv=None, *, engine=None, now: datetime | None = None) -> None:
    p = argparse.ArgumentParser(description="weekly drift monitor (spec 11)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out-root", type=Path, default=Path("data/drift"))
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--days", type=int, default=7)
    s.add_argument("--detector", default="text")
    s.add_argument("--model-version", default=None)
    s.add_argument("--date", default=None, help="sample date (default today, UTC)")
    r = sub.add_parser("record")
    r.add_argument("--dir", type=Path, required=True)
    h = sub.add_parser("history")
    h.add_argument("--detector", default="text")
    a = p.parse_args(argv)
    engine = engine or _engine()
    now = now or datetime.now(UTC)
    with Session(engine) as db:
        if a.cmd == "sample":
            day = date.fromisoformat(a.date) if a.date else now.date()
            version, items = sample_requests(
                db, now=now, n=a.n, days=a.days, detector=a.detector, model_version=a.model_version
            )
            out = a.out_root / day.isoformat()
            write_sample(out, version=version, detector=a.detector, sample_date=day, items=items)
            print(f"{len(items)} requests from {version} -> {out}/to_label.csv")
            print("Fill gold_label (hate|offensive|harassment|neutral|skip) without looking up")
            print("the model's label, then run: drift record --dir", out)
        elif a.cmd == "record":
            meta, pairs = read_labelled(a.dir)
            row = record_score(db, meta=meta, scores=score_pairs(pairs))
            print(f"{METRIC} {row.sample_date} {row.model_version}: {row.value:.4f} (n={row.n})")
        else:
            print(history_table(db, a.detector))


if __name__ == "__main__":
    main()
```

(`ml/pyproject.toml` already has `sqlalchemy` and `psycopg`; the API models come from the `--no-deps` install made by `make ml-install`.)

- [ ] **Step 4: Makefile targets**

Append to `Makefile`:

```makefile
.PHONY: drift-sample drift-record drift-history

drift-sample:
	cd $(ML) && python -m moderation_ml.eval.drift sample --out-root ../data/drift

drift-record:
	cd $(ML) && python -m moderation_ml.eval.drift record --dir ../data/drift/$(DATE)

drift-history:
	cd $(ML) && python -m moderation_ml.eval.drift history
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_drift.py -q`
Expected: PASS (6 tests). Then `make ml-test` — PASS.

- [ ] **Step 6: Spec note**

In `docs/spec/11-infra-devops-observability.md`, under the drift monitor bullet add:

```markdown
  <!-- added during Phase 6 --> Implemented as `ml/moderation_ml/eval/drift.py` (`make drift-sample`, `make drift-record DATE=YYYY-MM-DD`, `make drift-history`). Sample: up to 100 `text` requests with stored input from the last 7 days, served by the `active` text version, seeded by the sample date, written to `data/drift/<date>/`; the annotator file has no model label (blind relabel; `skip` drops a row). "F1 against the active model" = macro-F1 of the labels that version served vs the gold labels (same definition as `evaluate.py`). One `metrics_history` row per sample (`metric = drift_macro_f1`). Plotted on the Grafana dashboard until `/evaluation` exists (Phase 7).
```

- [ ] **Step 7: Commit**

```bash
cd ml && ruff format . && ruff check --fix . && cd ..
git status   # data/drift must not appear
git add ml/moderation_ml/eval/drift.py ml/tests/test_drift.py Makefile docs/spec/11-infra-devops-observability.md
git commit -m "feat(ml): weekly drift monitor writing metrics_history"
```

---

## Track F — Documentation and exit

### Task 16: Deployment guide, Makefile, phase report skeleton

**Files:**
- Create: `docs/phase-reports/phase6.md`
- Modify: `docs/deploy.md`, `Makefile`, `infra/k6/README.md`, `docs/spec/14-roadmap-gates.md`, `docs/superpowers/plans/README.md`

**Interfaces:**
- Consumes: everything above. No code; no new tests (documentation of steps whose code is tested in Tasks 1–15).

- [ ] **Step 1: Makefile**

Append to `Makefile`:

```makefile
.PHONY: obs replicas image-detector rollup-usage

obs:
	docker compose -f infra/docker-compose.yml --profile obs up -d prometheus grafana

replicas:
	RATE_LIMIT_BACKEND=postgres docker compose -f infra/docker-compose.yml --profile replicas up -d --build db api api-b

image-detector:
	docker compose -f infra/docker-compose.yml --profile image up -d --build image-detector

rollup-usage:
	cd $(API) && python -m moderation_api.cli rollup-usage
```

- [ ] **Step 2: `docs/deploy.md` — Phase 6 section**

Append a section `## 6. Operations and scale (Phase 6)` with these subsections, in this order, written as numbered owner steps (each with the exact commands or settings shown here):

1. **Connection budget.** Supabase's session pooler allows about 15 connections in total. Each API process opens up to `DB_POOL_SIZE + DB_MAX_OVERFLOW`. Set `DB_POOL_SIZE=4` and `DB_MAX_OVERFLOW=2` on every API Space (two replicas → at most 12), leaving room for the nightly jobs, the CLI and Grafana. Check Supabase → Database → connections after a load test. (The defaults 20/30 are for local Postgres.)
2. **Shared rate limit.** Set `RATE_LIMIT_BACKEND=postgres` on the API Space whenever more than one API process serves traffic (a second Space with the same image and the same `DATABASE_URL` is a second replica). The migration creates `rate_limit_buckets`; nothing else to do.
3. **Image detector Space.** Create a second Docker Space (CPU basic). Repository variable `HF_IMAGE_SPACE=<owner>/<image-space-name>`; the `image-space` job in `deploy-api.yml` pushes `apps/api` with `Dockerfile.image` as its `Dockerfile` and `infra/hf-space-image/README.md`. Image Space variables: `TEXT_DETECTOR=onnx`, `IMAGE_DETECTOR=clip`, `HF_MODEL_REPO`, secret `HF_TOKEN` (read), secret `DETECTOR_SHARED_TOKEN` (a long random string). Wait for `RUNNING` and `curl https://<owner>-<image-space-name>.hf.space/health` → `"status": "ok"`. Then on the API Space set `IMAGE_DETECTOR_URL=https://<owner>-<image-space-name>.hf.space`, secret `DETECTOR_SHARED_TOKEN` (same value), `IMAGE_DETECTOR=none`, `REQUIRE_DETECTORS=text,image`, and remove the `WITH_IMAGE=1` line from the API Space build if it was added in Phase 5 (the API no longer needs torch). Check `/health` on the API → `"image": "ok"` and one image through the playground.
4. **Usage rollup.** `.github/workflows/usage-rollup.yml` uses the `DATABASE_URL` repository secret (added in Phase 3). Run it once from the Actions tab; then `GET /v1/usage` with a key still returns the same days as before.
5. **Monitoring.** Local: `make obs` (Prometheus on `localhost:9090`, Grafana on `localhost:3001`, user `admin`, password `GRAFANA_ADMIN_PASSWORD` or `admin`). To watch the deployed API: copy `infra/prometheus/prometheus.space.yml`, put the API Space host in `targets`, start with `PROMETHEUS_CONFIG=prometheus.space.yml make obs`. For the drift panel against Supabase, create a read-only role and an RLS policy (the table has RLS on and no policies, so a non-owner role sees no rows without one):

```sql
CREATE ROLE grafana_reader LOGIN PASSWORD '<choose one>';
GRANT USAGE ON SCHEMA public TO grafana_reader;
GRANT SELECT ON public.metrics_history TO grafana_reader;
CREATE POLICY grafana_reader_select ON public.metrics_history FOR SELECT TO grafana_reader USING (true);
```

   and start Grafana with `GRAFANA_DB_HOST=<pooler host>:<port>`, `GRAFANA_DB_NAME=postgres`, `GRAFANA_DB_USER=grafana_reader` (plus the pooler's user suffix if it uses one), `GRAFANA_DB_PASSWORD=…`, `GRAFANA_DB_SSLMODE=require`. Alerts: in Grafana → Alerting → Contact points, add one (e.g. email; needs SMTP settings) and route the `Moderation` folder to it. A hosted Grafana/Prometheus works the same way with these files imported; the choice of host is the owner's.
6. **Weekly drift sample.** Every week (same weekday): `DATABASE_URL=<prod> make drift-sample` → open `data/drift/<date>/to_label.csv`, fill `gold_label` without looking at the model's output (`skip` for unusable rows) → `DATABASE_URL=<prod> make drift-record DATE=<date>` → `make drift-history`. Never commit `data/drift/`. After four weeks the drift panel shows four points.
7. **GPU demonstration (once).** On a GPU host of your choice (Modal, RunPod, HF Spaces GPU or similar; may be paid): build `docker build -f apps/api/Dockerfile.image --build-arg TORCH_INDEX=<CUDA wheel index matching the host driver, from pytorch.org> -t moderation-image-gpu apps/api`, run it with `--gpus all` (or the host's equivalent), env `IMAGE_DEVICE=cuda`, `TEXT_DETECTOR=onnx`, `IMAGE_DETECTOR=clip`, `HF_MODEL_REPO`, `HF_TOKEN`, `DETECTOR_SHARED_TOKEN`, port 8001. Check `/health` shows `"device": "cuda"`. Point a local API (`IMAGE_DETECTOR_URL=<gpu host url>`) at it, run `infra/k6/image.js`, save the summary as `infra/k6/results/<date>-gpu/image.json`, record p50/p95 and the host type in `docs/phase-reports/phase6.md`, then tear the host down.

- [ ] **Step 3: k6 README**

In `infra/k6/README.md` add a section `## Image detector on GPU (Phase 6)` that points to `docs/deploy.md` section 6.7 and states the results path `results/<date>-gpu/image.json`.

- [ ] **Step 4: Phase report skeleton**

Create `docs/phase-reports/phase6.md`:

```markdown
# Phase 6 — Operations and scale

## What shipped

- `/metrics` (HTTP metrics + `moderation_label_total`, `detector_latency_seconds`, `detector_errors_total`, `rate_limited_total`, `review_items_created_total`, review-queue and shadow gauges)
- JSON access log (structlog), no request text
- Grafana dashboard `infra/grafana/moderation.json`, alert rules `infra/grafana/provisioning/alerting/rules.yml`
- `RATE_LIMIT_BACKEND=postgres` (`rate_limit_buckets`)
- Image detector container (`Dockerfile.image`, `detector_server`) behind `HttpDetector`; `IMAGE_DEVICE`
- `usage_daily` nightly (`usage-rollup.yml`); `/v1/usage` reads it
- Drift monitor `ml/moderation_ml/eval/drift.py` → `metrics_history`

## Exit criteria

| criterion | evidence | status |
| --- | --- | --- |
| `/metrics`, Grafana dashboard, alerts configured | CI `ops` job (Grafana provisioned, Prometheus scraping); hosted setup | pending |
| drift monitor has ≥ 4 weekly samples plotted | `make drift-history` output; dashboard screenshot | pending (needs 4 weeks) |
| image detector in its own container via `HttpDetector` | CI `ops` job; image Space `/health` | pending |
| `RATE_LIMIT_BACKEND=postgres` works with 2 API replicas | CI `ops` job (5/min key, 10 alternating requests) | pending |
| GPU deployment demonstrated once | `infra/k6/results/<date>-gpu/image.json`, host type | pending |
| `usage_daily` materialised nightly; `/v1/usage` reads it | `usage-rollup.yml` run log; tests | pending |

## Measurements

- GPU image latency p50/p95: pending
- Supabase connections with 2 replicas under load: pending

## Drift samples

(paste `make drift-history` here)

## Known gaps

- pending
```

- [ ] **Step 5: Roadmap and plans index**

In `docs/spec/14-roadmap-gates.md`, under `## Phase 6 — Operations and scale`, add the line ``Plan: `docs/superpowers/plans/2026-12-10-phase6-ops-scale.md` `` (the owner moves this plan from `.superpowers/sdd/pending-plans/` to `docs/superpowers/plans/` when approving it). In `docs/superpowers/plans/README.md`, set Phase 6's plan to `2026-12-10-phase6-ops-scale.md` and its status to `in progress`.

- [ ] **Step 6: Final checks and commit**

Run: `make test && make lint && make ml-test`
Expected: all PASS.

```bash
git status   # no .env, data/, artifacts/
git add Makefile docs/deploy.md infra/k6/README.md docs/phase-reports/phase6.md docs/spec/14-roadmap-gates.md docs/superpowers/plans/README.md
git commit -m "docs: Phase 6 deployment, monitoring, drift and GPU runbook"
```

### Task 17: Deploy, observe and close the phase (owner)

**Files:**
- Modify: `docs/phase-reports/phase6.md`, `docs/spec/14-roadmap-gates.md`, `docs/superpowers/plans/README.md`
- Create: `infra/k6/results/<date>-gpu/image.json`

Every step here needs an account, a host or real time. Follow `docs/deploy.md` section 6.

- [ ] **Step 1 (owner, 17.1):** Merge `phase6-ops` to `main` after CI (including `ops`) is green. Wait for the API Space to restart; `/health` 200. Supabase advisor: the three new tables show "RLS enabled, no policy".
- [ ] **Step 2 (owner, 17.2):** Set `DB_POOL_SIZE=4`, `DB_MAX_OVERFLOW=2`, `RATE_LIMIT_BACKEND=postgres` on the API Space. Run `make load` against the Space once and note the peak connection count from the Supabase dashboard in the report.
- [ ] **Step 3 (owner, 17.3):** Image detector Space as in `docs/deploy.md` 6.3. Evidence: API `/health` shows `"image": "ok"`; one playground image moderated; the response's `model_version` is the image artifact's version.
- [ ] **Step 4 (owner, 17.4):** Run `usage-rollup.yml` by hand; confirm the next scheduled run succeeds the following night.
- [ ] **Step 5 (owner, 17.5):** Monitoring against the Space; contact point added; take a dashboard screenshot (store outside git or under `docs/phase-reports/` if it contains no user content).
- [ ] **Step 6 (owner, 17.6):** GPU demonstration; commit `infra/k6/results/<date>-gpu/image.json`; record host type and p50/p95; tear down.
- [ ] **Step 7 (owner, 17.7):** Four weekly drift samples (`make drift-sample` → relabel → `make drift-record`); paste `make drift-history` into the report; check the Grafana drift panel shows four points.
- [ ] **Step 8 (agent or owner): report and gates.** Fill `docs/phase-reports/phase6.md` from the evidence above (no invented numbers; anything not yet measured stays **pending**). Tick the Phase 6 boxes in `docs/spec/14-roadmap-gates.md` that are met and verified by someone other than the person who did the work (spec 14); leave the others open with a one-line reason. Set Phase 6's status in `docs/superpowers/plans/README.md` to `done` or `in progress`.

```bash
git add docs/phase-reports/phase6.md docs/spec/14-roadmap-gates.md docs/superpowers/plans/README.md infra/k6/results
git commit -m "docs: Phase 6 deployment evidence and exit status"
```

---

## Phase 6 exit checklist

- [ ] `/metrics` (Tasks 1–4), Grafana dashboard and alerts configured (Tasks 13, 14, 17.5)
- [ ] Drift monitor has ≥ 4 weekly samples plotted (Tasks 5, 13, 15, 17.7)
- [ ] Image detector in its own container via `HttpDetector` (Tasks 9–12, 14, 17.3)
- [ ] `RATE_LIMIT_BACKEND=postgres` works with 2 API replicas (Tasks 5, 6, 14)
- [ ] GPU deployment of the image detector demonstrated once (Tasks 11, 12, 17.6)
- [ ] `usage_daily` materialised nightly; `/v1/usage` reads it (Tasks 5, 7, 8, 17.4)

## Self-review notes

- Spec 11 coverage: compose services `image-detector` 8001 from `Dockerfile.image`, `prometheus` 9090, `grafana` 3001 with dashboards in `infra/grafana/` (T12, T13); env `RATE_LIMIT_BACKEND` (T6), `IMAGE_DETECTOR_URL` → `HttpDetector` (T10), `IMAGE_DETECTOR_TIMEOUT_S` (T10 client timeout + registry timeout); instrumentator metrics and the five custom counters (T1, T2); dashboard panels RPS, p50/p95/p99, error rate, label distribution, review queue depth, shadow agreement (T4, T13); the three alerts (T13); drift job sample 100 / export / F1 / `metrics_history` / plotted (T5, T13, T15; `/evaluation` is Phase 7); structlog line with request_id, key prefix, endpoint, label, latency, no raw text (T3); hosting upgrade path to a GPU host (T11, T12, T16, T17); k6 image run on GPU (T16, T17). CI job additions (T14) do not change the four spec 11 jobs.
- Spec 03: `usage_daily` exactly as specified (+ `created_at` like every table) (T5); new tables documented (T5). Spec 02: `/metrics` content, `/v1/usage` source, rate limiting across replicas (T1, T6, T8); `/v1/usage` response shape unchanged. Spec 04/07: `HttpDetector`, detector server protocol, `IMAGE_DEVICE` (T10, T11).
- Types and names used across tasks: `PROCESS_REGISTRY`, `MODERATION_LABELS`, `DETECTOR_LATENCY`, `DETECTOR_ERRORS`, `RATE_LIMITED`, `REVIEW_ITEMS_CREATED` (T1) used in T2/T3 and tests; `log_fields()` (T3) used by `auth._seen` and `_count_request`; `ops_request(...)` and `sample(...)` (T2 helpers) used in T4, T7, T8; `UsageDaily`, `RateLimitBucket`, `MetricsHistory` (T5) used in T6, T7, T8, T15; `as_date`, `usage_rows`, `watermark` (T7) used in T8; `WireInput`, `encode_input`, `decode_input`, `create_detector_app` (T9) used in T10 and the CI override; `DetectorUnavailable`, `HttpDetector._client`, `_make_client` (T10) used in tests; `image_device` (T9 setting) used in T11, T12; alert uids and dashboard uid (T13) checked by `ops_smoke.py` (T14); `REPO`, `_yaml` (T12 test module) reused in T13/T14 tests; `create-key --rate-limit` (T6) used by the CI job (T14); `METRIC = "drift_macro_f1"` (T15) matches the dashboard SQL (T13).
- Offline tests: no task's tests need network, Docker, GPU or weights; the Postgres concurrency test is skipped on SQLite and runs in CI's Postgres pass; torch tests use `importorskip`. Docker-based verification is the CI `ops` job (and optional local runs).
