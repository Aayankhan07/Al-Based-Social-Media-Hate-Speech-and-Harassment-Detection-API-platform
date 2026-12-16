# Phase 7 report: benchmark, security, release

Working record. Every value is copied from a produced file or marked **pending**.

Plan: `docs/superpowers/plans/2026-12-10-phase7-benchmark-release.md`. Specs: 12, 13, 10.

Status: **in progress**. Code and documents are written; the three CPU systems are benchmarked (2026-12-16). The two GPU systems, the cost column, the remaining owner steps and the live extension and outside-developer checks have not happened.

| exit criterion (spec 14) | status | evidence |
| --- | --- | --- |
| Benchmark table for Detoxify, Llama Guard 3, ShieldGemma, baseline, ours: same test set and adversarial suite, latency and cost | partly done: ours, baseline and Detoxify measured; Llama Guard 3, ShieldGemma and all costs pending | `docs/benchmark/2026-12-16.md` |
| Model card generated and published on `/evaluation` | card generated; not yet attached to an active version, so `/evaluation` does not show it | `docs/model-card.md`, console `/evaluation` |
| OWASP API checklist completed; `pip-audit`/`npm audit` clean or triaged | review written, findings open | `docs/security-review.md`, `docs/security/dependency-audit.md` |
| Chrome extension demo works on a live YouTube page | pending (built and unit-tested; never run on a live page) | screen recording (owner) |
| Outside developer integrates from the docs alone in < 30 minutes | pending | `docs/release/outside-developer-test.md` |
| Final report and presentation | skeletons only | `docs/final-report.md`, `docs/presentation-outline.md` |

## Benchmark runs

Run on 2026-12-16 on the full test split (22,029 items) and the 500-item adversarial suite; all three runs carry the same item and suite hashes. Results: `docs/benchmark/2026-12-16.md` and `.json`.

| system | where it ran | run file | status |
| --- | --- | --- | --- |
| ours (`text-xlmr-2026.12.13-f23d`) | laptop CPU (Intel Core i3-6100) | `ml/artifacts/benchmark/runs/ours.json` | done |
| baseline (`text-tfidf-baseline-ec2fdaae`) | laptop CPU (Intel Core i3-6100) | `.../baseline.json` | done |
| detoxify (`detoxify-0.5.4-unbiased`) | laptop CPU (Intel Core i3-6100) | `.../detoxify.json` | done |
| llama_guard_3 | pending (owner GPU) | `.../llama_guard_3.json` | pending |
| shieldgemma | pending (owner GPU) | `.../shieldgemma.json` | pending |

Runbook: `docs/benchmark-runbook.md`.

How to read the results:

- Ours has the highest overall macro-F1 (0.781, against 0.745 for the baseline and 0.489 for Detoxify). The gain over the baseline comes from English (0.767 against 0.724). On Urdu (0.856 against 0.860) and Roman Urdu (0.763 for both) the much simpler baseline does as well.
- The baseline flags fewer neutral identity sentences (false-positive rate 0.013, against 0.050 for ours and 0.030 for Detoxify) and is faster (median 2.3 ms against 33.1 ms). Ours loses the least accuracy under attack (mean 0.41 points, against 1.09 and 1.86).
- Detoxify does better than ours on the Jigsaw slice (0.704 against 0.676). Its `unbiased` model is listed under Jigsaw's 2019 Unintended Bias challenge, while our `jigsaw` data is the 2018 Toxic Comment set. Overlap between its training data and our test items is possible and was not verified.
- Detoxify's README does not list Urdu or Roman Urdu among its languages, so its `ur` and `ur-Latn` scores show a language gap, not a like-for-like comparison. Its scores also pass through an approximate label mapping, published with the table.
- For our model this run differs from the Phase 2 `metrics.json`: identity false-positive rate 0.050 against 0.055, `sexual_orientation` 0.281 against 0.344, mean adversarial drop 0.41 against 0.80 points. The cause was not investigated. The Phase 2 bias gate stays **not met**: `sexual_orientation` is above the 0.15 limit in both.
- The laptop slept during the Detoxify run, which resumed from its prediction cache. Latency for all three systems was measured again afterwards, one system at a time, on 100 single texts each.

## New Space variables (per-address rate limit)

| variable | value at first deploy | meaning |
| --- | --- | --- |
| `IP_RATE_LIMIT_PER_MIN` | `0` (disabled), set before the merge; the deploy workflow also sets it as image ENV on the API Space | requests per minute per client address, in front of authentication; the code default is 200. Per-key limits stay active whatever this is |
| `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS` | `0` | how many trusted proxies sit in front of the API: 0 uses the connection address and ignores `X-Forwarded-For`; N takes the Nth entry from the right |

Behind Hugging Face's proxy uvicorn may see only the proxy's address, so 200 per minute would be shared by every caller. The Space's real hop count is not known and no value is promised. Procedure and the two checks: `docs/deploy.md` section 3. Keep it enabled only if both hold, otherwise set `IP_RATE_LIMIT_PER_MIN=0` again. Result of the checks: **pending** (not run; no access to the Space).

## Everything that is new for the deploy

One list for the owner. Nothing here is live until the branch is merged to `main` (merging deploys the API Space automatically through `deploy-api.yml`). Nothing was deployed or checked against the Space from this work.

Before merging:

1. Space variables `IP_RATE_LIMIT_PER_MIN=0` and `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS=0` (table above). The deploy workflow also appends `ENV IP_RATE_LIMIT_PER_MIN=0` to the API Space's Dockerfile; a Space variable overrides it.
2. Repository variable `HF_SPACE` (existing) and, only if used, `HF_IMAGE_SPACE`; no new secrets.

What changes in the API image and its behaviour once deployed:

| what | where | effect |
| --- | --- | --- |
| Per-address rate limit, `IP_RATE_LIMIT_PER_MIN` (code default 200) and `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS` | `ratelimit.py`, `settings.py`, `main.py` | off on the Space until the two checks in `docs/deploy.md` section 3 pass |
| Request-body cap before parsing and before auth (413 `payload_too_large`) | `body_limit.py`, `main.py`, `detector_server.py` | JSON routes 256 KiB or more, image and thread caps derived from settings; valid requests unchanged (spec 02) |
| `GET /v1/models/active` (public, whitelisted metrics) | `routers/models.py` | the console `/evaluation` page reads it; empty until a model card and benchmark block are attached |
| `attach-metrics` CLI check (`systems.ours.version` must equal the version) | `cli.py` | owner step 4 below |
| Key creation retries on a prefix collision; a console token without `sub` answers 401 | `routers/keys.py`, `auth_console.py` | no 500s there |
| `apps/api/requirements.lock`, `scripts/lock.sh` | `apps/api` | audited in CI; the Docker image still installs from `pyproject.toml` (F16) |
| Workflows: `deploy-api.yml` deploys only for pushes to this repository (or manual dispatch) with `contents: read`; `ci.yml` least-privilege permissions; new weekly `security.yml` (`pip-audit`, `npm audit`) | `.github/workflows/` | no new secrets |
| Console: `/evaluation` page, accurate home text | `apps/console` | deployed by Vercel from `main` |
| Extension (not deployed; loaded unpacked) | `apps/extension` | shared request queue, 429 pause, 401/403 stop |
| Benchmark and model card tooling | `ml/` | runs on the owner's or a laptop; no deploy |

No database migration is part of this phase. The first deploy after the merge also needs the owner steps below.

## Extension live demo

Pending: date, video, selectors that needed changes.

## Not run in this phase

- Nothing was run against the live API, the Hugging Face Space, Supabase or Vercel.
- No local Postgres and no Docker: Postgres-only tests (`TEST_DATABASE_URL`) and the container builds were not run; CI runs the former. Installing `apps/api/requirements.lock` in a Linux container was not tested.
- The extension was not run on a live YouTube page.
- The outside-developer test has no participant yet.
- Whether the production Space has `ENFORCE_ACTIVE_VERSION=true`, `RATE_LIMIT_BACKEND=postgres` or `IP_RATE_LIMIT_PER_MIN=0` was not checked.
- Llama Guard 3 and ShieldGemma are gated models and need the owner's GPU and licence acceptance.
- The own dataset was never collected, so no own-data result or inter-annotator κ exists.

## Known gaps

The full list, with severity and owner, is in `docs/security-review.md` (Findings F1 to F27; F4 (request-body cap), F17 (workflow deploy condition and permissions), F21, the prefix retry in F24 and part (a) of F27 are fixed on this branch and not live until it is merged, the rest are open; the ones that need an owner decision or a fix are marked there). The ones that matter most for release:

- F1 and F2: the per-address limit is off at first deploy, so invalid keys are not throttled until the owner runs the two checks.
- F11: the console sets no security headers.
- F14 and F16: model artifacts are fetched without a pinned revision or checksum, and the Docker image installs from `pyproject.toml` ranges, not from the audited lock.
- Open from earlier phases: the Phase 2 identity-template gate (`docs/phase-reports/phase2.md`), the Phase 3 owner review cycle and shadow promotion (`phase3.md`), and the Phase 4, 5 and 6 items marked pending in their reports.

## Owner steps

1. **Before merging to `main`** (merging deploys automatically), set the Space variables `IP_RATE_LIMIT_PER_MIN=0` and `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS=0`. The deploy workflow also bakes `ENV IP_RATE_LIMIT_PER_MIN=0` into the API Space's Dockerfile, so a forgotten variable is safe. After the deploy, run the two checks in `docs/deploy.md` section 3 and record the result here.
2. Set `ENFORCE_ACTIVE_VERSION=true` and decide the other open findings (`docs/security-review.md`).
3. Run Llama Guard 3 and ShieldGemma on a GPU host and send the run files for `combine` (`docs/benchmark-runbook.md`); supply price sources for the cost column.
4. Generate and attach the model card and benchmark block to the active version, and confirm `/evaluation` shows them.
5. Fill the "Before you start" box in `docs/quickstart.md` and run the outside-developer test; record the timing sheet.
6. Run the extension on a live YouTube page and record the demo (Task 18.7).
7. Complete the final report and presentation from the named sources.
