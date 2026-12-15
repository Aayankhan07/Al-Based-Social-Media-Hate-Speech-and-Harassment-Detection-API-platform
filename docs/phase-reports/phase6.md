# Phase 6 — Operations and scale

Status: **in progress**. The code and the runbook (`docs/deploy.md` section 7) are written. Nothing has been run on Docker, Postgres, a GPU or the hosted services yet, so every measurement below is pending.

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

- The Postgres-only tests (run only when `TEST_DATABASE_URL` is set) and the CI `ops` job have not been run yet.
- CUDA has not been run: `IMAGE_DEVICE=cuda` is untested on a real GPU.
- The real CLIP image detector has not been run over HTTP (the container, `HttpDetector` and the Space are untested with real weights).
- The drift panel needs four weekly samples; the neutral-drift alert can be noisy until Prometheus holds 7 days of history.
- The rate limiter timeout (`RATE_LIMIT_TIMEOUT_S`, 5 s) and the four-worker throughput bound (about 4 / round-trip time) are estimates for a database about 250 ms away; load test before relying on them.
- The final fix wave (leak in `/metrics`, per-detector pools, detector server guard, hidden SQL parameters, pinned Prometheus and Grafana images, drift sample hardening) was checked with SQLite and unit tests only; the Postgres-only tests and the CI `ops` job still have not run.
