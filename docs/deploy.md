# Deployment (free tier)

Phase 1 runs on three free services:

| Part | Host | Source |
| --- | --- | --- |
| Moderation API | Hugging Face Space (Docker SDK, CPU) | `apps/api`, pushed by `.github/workflows/deploy-api.yml` |
| Database and console sign-in | Supabase (Postgres + Auth) | migrations run by the API container at start |
| Developer console | Vercel | `apps/console` |
| Model artifacts | private Hugging Face model repo | uploaded by hand after training |

Nothing below is done automatically the first time. Each step needs an account owner.

## 1. Model artifacts

After training and exporting (see `ml/notebooks/train_colab.md`) you have `artifacts/text/` (and, once trained, `artifacts/langid/`). Upload them to a **private** model repo:

    huggingface-cli upload <owner>/moderation-artifacts artifacts/text text --private
    huggingface-cli upload <owner>/moderation-artifacts artifacts/langid langid --private

Upload the whole directory: `model.onnx`, `model.fp32.onnx`, `model.onnx.data`, `tokenizer/`, `labels.json`, `targets.json`, `version.txt`, `metrics.json`.

Create a fine-grained Hugging Face token with **read** access to that repo (used by the Space) and a separate token with **write** access to the Space (used by GitHub Actions).

## 2. Supabase

1. Create a project.
2. Database → Connection string → use the **pooler** URI, add `?sslmode=require`, and change the scheme to `postgresql+psycopg://`. This is `DATABASE_URL`.
3. Authentication → Providers → enable Email (magic link). Add the console URL to the redirect allow-list (`https://<console>.vercel.app/keys`).
4. Google sign-in (recommended; the built-in email sender allows only a few emails per hour):
   - Google Cloud Console → APIs & Services → OAuth consent screen: External, app name, support email; publish it (or add testers).
   - Credentials → Create credentials → OAuth client ID → Web application. Authorised redirect URI: `https://<project-ref>.supabase.co/auth/v1/callback`.
   - Supabase → Authentication → Sign In / Providers → Google: enable, paste the client ID and client secret.
   - Authentication → URL Configuration: Site URL = the console URL; Redirect URLs include `https://<console>.vercel.app/**`.
5. Project settings → API → copy the project URL and anon key (console) and the JWT secret (API, `SUPABASE_JWT_SECRET`).

Lock the API tables away from Supabase's Data API. Only the API container (role `postgres`, which bypasses RLS) uses them, so enable RLS with no policies and revoke `anon`/`authenticated` on every table in `public`. Do this again after any Alembic migration that adds a table:

```sql
DO $$ DECLARE t text; BEGIN
  FOR t IN SELECT tablename FROM pg_tables WHERE schemaname = 'public' LOOP
    EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format('REVOKE ALL ON public.%I FROM anon, authenticated', t);
  END LOOP;
END $$;
```

The Supabase advisor then reports "RLS enabled, no policy" for each table; that is intended.

The API verifies console sessions with whichever signing method the project uses: asymmetric signing keys (ES256/RS256, the default for new projects) are fetched from `<SUPABASE_URL>/auth/v1/.well-known/jwks.json`, so the API needs `SUPABASE_URL`; tokens signed with the legacy HS256 secret need `SUPABASE_JWT_SECRET`. Setting both is fine.

## 3. Hugging Face Space (API)

1. Create a Space: SDK **Docker**, hardware **CPU basic**, visibility as you choose.
2. Space settings → Variables and secrets:

| name | kind | value |
| --- | --- | --- |
| `DATABASE_URL` | secret | from Supabase step 2 |
| `SUPABASE_URL` | variable | Supabase project URL (verifies ES256/RS256 console sessions) |
| `SUPABASE_JWT_SECRET` | secret | from Supabase step 4 (only for legacy HS256 sessions) |
| `HF_TOKEN` | secret | read token for the artifacts repo |
| `HF_MODEL_REPO` | variable | `<owner>/moderation-artifacts` |
| `TEXT_DETECTOR` | variable | `onnx` |
| `IMAGE_DETECTOR` | variable | `clip` |
| `REQUIRE_DETECTORS` | variable | `text,image` |
| `LANGID_DETECTOR` | variable | `charngram` once `langid/` is uploaded, else `heuristic` |
| `LANGID_MODEL_PATH` | variable | `./artifacts/langid` |
| `ENV` | variable | `prod` |
| `ENFORCE_ACTIVE_VERSION` | variable | `true` after the bootstrap in section 6 (Phase 3) |
| `SHADOW_TEXT_DETECTOR` | variable | `none`; `onnx` while a text candidate is in shadow |
| `SHADOW_TEXT_MODEL_PATH` | variable | `./artifacts/text-shadow` (default) |
| `CORS_ORIGINS` | variable | `https://<console>.vercel.app` |
| `ONNX_THREADS` | variable | `2` |
| `IP_RATE_LIMIT_PER_MIN` | variable | `0` on first deploy (see "Per-address limit" below); set it **before** merging to `main`, which deploys automatically. The deploy workflow also bakes `ENV IP_RATE_LIMIT_PER_MIN=0` into the API Space's Dockerfile, so a forgotten variable is safe (a Space variable overrides image ENV at run time) |
| `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS` | variable | `0` until the checks below pass; also set before merging |

**Per-address limit (`IP_RATE_LIMIT_PER_MIN`).** Behind Hugging Face's proxy, uvicorn may see only the proxy's address, so the default 200/min would be shared by every caller. Procedure:

1. Before merging to `main` (merging deploys automatically): set the Space variables `IP_RATE_LIMIT_PER_MIN=0` and `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS=0`. The per-key limits stay active. As a second safeguard `deploy-api.yml` appends `ENV IP_RATE_LIMIT_PER_MIN=0` to the API Space's Dockerfile (not to the image-detector Space), so a forgotten variable leaves the limit off; the variable wins over it at run time. The code default stays 200.
2. The owner may then enable it: set `IP_RATE_LIMIT_PER_MIN=200` and `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS=1` and restart the Space. Run two checks with requests that carry no API key (each answers `401` until the limit is hit):
   Both checks are one fast burst: the bucket refills about 3.3 tokens per second, so a slow loop never reaches the limit and follow-up requests sent late see a refilled bucket. Send the burst in parallel, then send the follow-ups immediately after the first `429`:

       burst() { seq 1 400 | xargs -P 40 -I{} curl -s -o /dev/null -w "%{http_code}\n" "$@" https://<owner>-<space-name>.hf.space/v1/usage | sort | uniq -c; }
       burst                                  # network A: expect mostly 401 then 429 (about 200 of each)

   - (a) Immediately after a burst from network A that produced `429`s, send a few requests from network B (another connection, for example a phone hotspot). They must get `401`. If they get `429`, all callers share one bucket: increase `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS`. If the bucket stays shared at every hop count (the proxy sends no `X-Forwarded-For`), set `IP_RATE_LIMIT_PER_MIN=0` again.
   - (b) Immediately after a burst from network A, run one burst from network A with a made-up but **valid** address in the header, chosen once per burst from the documentation range: `burst -H "X-Forwarded-For: 203.0.113.$((RANDOM % 254 + 1))"`. (An invalid address, such as `1.2.3.$RANDOM` with a number above 255, is ignored and the limiter falls back to the connection address, which makes the check pass for the wrong reason.) With a correct hop count the limiter keys on the address the proxy wrote, not on yours, so network A's bucket is still empty and nearly all responses are `429` (it refills only about 3 per second). With a hop count that is too large the limiter keys on your made-up entry, whose bucket is fresh: you see about 200 `401` and then `429`. In that case the header is under the client's control: decrease the hop count. If the proxy adds no `X-Forwarded-For` at all, the check cannot tell, and the limit stays off.
3. Keep it enabled only if both checks hold; otherwise set `IP_RATE_LIMIT_PER_MIN=0` again. The Space's real hop count is not known here, so no value is promised.

**uvicorn's own proxy handling.** The Dockerfile starts uvicorn 0.55.0 (the version installed in `apps/api/.venv`) without `--forwarded-allow-ips`, so its `ProxyHeadersMiddleware` is on (default) and runs before our middleware. In that version, only when the connecting host is in `FORWARDED_ALLOW_IPS` (default `127.0.0.1`), it joins all `X-Forwarded-For` values, walks them from the right, and sets `request.client` to the first entry that is not itself a trusted host (if all are trusted, the left-most). From any other connecting host it changes nothing. So with the default, our `hops=0` really is the connection address. **Never set `FORWARDED_ALLOW_IPS=*` on the Space**: uvicorn would then take the left-most `X-Forwarded-For` entry, which the client writes, as the address, and a client could pick its own address even with `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS=0`. Leave the default. If the proxy's address were in `FORWARDED_ALLOW_IPS`, uvicorn would already have replaced `request.client` and the hop count would apply to the remaining header.

The console calls the API from the user's browser (every `apiFetch` caller is a client component; the server-rendered pages make no API request), so each user has their own address and Vercel's servers are not a shared caller. A server-side caller (a customer backend, k6 from one machine) shares one address for all its traffic. Raise or disable the limit for load tests (`IP_RATE_LIMIT_PER_MIN=0` in `apps/api/.env`, or the `api` service environment in `infra/docker-compose.yml`). The limit is per process and holds at most 10,000 addresses.

At start the container runs `scripts/fetch_artifacts.py` (downloads `text/` and `langid/` from `HF_MODEL_REPO` when `artifacts/text/model.onnx` is missing), then `alembic upgrade head`, then uvicorn on port 8000.

The deploy workflow builds the Space without the image stack by default. To serve images:

1. Build once locally first: `docker build --build-arg WITH_IMAGE=1 apps/api`.
2. Image builds are enabled in the workflow's prepare step (`sed -i 's/^ARG WITH_IMAGE=0/ARG WITH_IMAGE=1/' space/Dockerfile` in `.github/workflows/deploy-api.yml`). <!-- changed during Phase 5: enabled after the Space ran IMAGE_DETECTOR=clip on 2026-12-12 -->
3. Upload `image/` (including `version.txt`) to `HF_MODEL_REPO`, and only then set `IMAGE_DETECTOR=clip` on the Space; otherwise startup fails for all detectors. `image/` is fetched from `HF_MODEL_REPO` at start.

`TEXT_EXPLANATIONS` also controls whether image explanations are deferred (`deferred`) or computed inline (`sync`).

3. In GitHub → Settings → Secrets and variables → Actions:
   - secret `HF_TOKEN`: write token for the Space
   - variable `HF_SPACE`: `<owner>/<space-name>`

`deploy-api.yml` then pushes `apps/api` plus `infra/hf-space/README.md` to the Space after every green CI run on `main`, or on manual dispatch.

## 4. Vercel (console)

Import the GitHub repo, set **Root Directory** to `apps/console`, and set:

| name | value |
| --- | --- |
| `NEXT_PUBLIC_API_BASE_URL` | `https://<owner>-<space-name>.hf.space` |
| `NEXT_PUBLIC_SUPABASE_URL` | Supabase project URL |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Supabase anon key |

Never set `NEXT_PUBLIC_E2E` in a deployment: it replaces sign-in with a test route.

## 5. Smoke test

    curl https://<owner>-<space-name>.hf.space/health
    # sign in to the console, create a key, then:
    curl -X POST https://<owner>-<space-name>.hf.space/v1/moderate/text \
      -H "Authorization: Bearer mk_live_..." -H "content-type: application/json" \
      -d '{"text":"hello there"}'

Load test from a laptop (raise the load key's `rate_limit_per_min` first, see `infra/k6/README.md`):

    make load API_BASE_URL=https://<owner>-<space-name>.hf.space API_KEY=mk_live_...

If the free Space cannot sustain 50 req/s, record what it achieved and use the p95 measured on a 2-vCPU container as the official figure, with the reason, in `docs/phase-reports/phase1.md`.

## 6. Review and model governance (Phase 3)

All commands run from the repository root with `DATABASE_URL` set to the Supabase pooler URI (section 2). API commands use `apps/api/.venv/Scripts/python -m moderation_api.cli` (run inside `apps/api`); ml commands use `ml/.venv/Scripts/python -m …`.

**Tables.** The Phase 3 migration runs at container start and enables RLS on `shadow_predictions` and `audit_log` and revokes `anon`/`authenticated` itself. Check Supabase → Advisors: both show "RLS enabled, no policy". If not, run the SQL block in section 2.

**Roles.** A user signs in to the console once, then: `python -m moderation_api.cli set-role --id <supabase user id> --role reviewer` (or `admin`). The user id is shown on `/review` to users without the role. Every change is in `audit_log` (`user.role_changed`).

**Artifact layout in `HF_MODEL_REPO`.** `text/` = the active text model (what the Space loads), `text-shadow/` = the text model in shadow, `versions/<version>/` = every registered version, kept for rollback. Upload a directory with `hf upload <owner>/moderation-artifacts <local dir> <path in repo> --repo-type model`; download one with `hf download <owner>/moderation-artifacts --include "versions/<version>/*" --local-dir <dir> --repo-type model`.

**Bootstrap (once).** For the model currently in `text/` (and `image/` when `IMAGE_DETECTOR=clip`):
1. Upload the same directory to `versions/<version>/` (`version` = its `version.txt`).
2. `ml/.venv/Scripts/python -m moderation_ml.export.register --artifact <local dir> --uri hf://<owner>/moderation-artifacts/versions/<version> --detector text --actor <you>`
3. `python -m moderation_api.cli promote <version> active --actor <you>` (allowed because the detector has no active version yet).
4. Set the Space variable `ENFORCE_ACTIVE_VERSION=true` and restart. `/health` must answer 200; if the container stops, its log says which version does not match.

<!-- added during Phase 3 -->
**What `ENFORCE_ACTIVE_VERSION=true` requires at startup.** The API refuses to start unless every loaded detector has an `active` row in `model_versions`, and the detector's loaded `version` equals that row's version. This includes the `image` detector, even when it is a stub: register and promote an `image` version too (use `--detector image`) before turning the flag on, or leave the flag `false`. A configured shadow detector (`SHADOW_TEXT_DETECTOR` not `none`) must likewise match a `shadow` row in `model_versions`, so register and start the shadow (below) before setting `SHADOW_TEXT_DETECTOR=onnx`.

**Candidate → shadow.**
1. Upload the new artifact to `versions/<version>/` and to `text-shadow/`.
2. Register it (as in bootstrap step 2).
3. `/admin/models` → "Start shadow" (or `promote <version> shadow`).
4. Set `SHADOW_TEXT_DETECTOR=onnx` and restart. Live text requests are now also scored by the shadow; the report is at `/admin/models/<version>`.

**Shadow → active.**
1. When the report shows ≥ 1,000 predictions, "Activate" (or `promote <version> active [--note "…"]`). A 409 lists what blocks it; an override note lifts only the agreement rule.
2. Upload the candidate directory to `text/` (same file names as before, so every file is replaced).
3. Set `SHADOW_TEXT_DETECTOR=none` and restart. With `ENFORCE_ACTIVE_VERSION=true` the container refuses to start if `text/version.txt` is not the active row, so upload before restarting.

**Rollback.** `/admin/models` → "Roll back to this" on the previous version (or `promote <old version> active`), download `versions/<old version>/`, upload it to `text/`, restart.

**Retention purge.** Add the repository secret `DATABASE_URL` (pooler URI) in GitHub → Settings → Secrets and variables → Actions. `.github/workflows/purge-inputs.yml` runs daily at 03:17 UTC; run it once by hand (Actions → purge-inputs → Run workflow) and check the log line `purged inputs of N requests`.

## 7. Operations and scale (Phase 6)

Do the steps in order. Nothing here is automatic the first time. Commands run from the repository root unless a step says otherwise.

### 7.1 Connection budget

Supabase's session pooler allows about 15 connections in total. Each API process opens up to `DB_POOL_SIZE + DB_MAX_OVERFLOW`.

1. On every API Space set the variables `DB_POOL_SIZE=4` and `DB_MAX_OVERFLOW=2`. With two replicas that is at most 12 connections, which leaves room for the nightly jobs, the CLI and Grafana. (The defaults 20 and 30 are for local Postgres and would exhaust the pooler.)
2. Every Postgres connection uses a 10 second connect timeout, so an unreachable database fails a request instead of hanging it.
3. After a load test, check Supabase → Database → connections.

### 7.2 Shared rate limit

1. Set `RATE_LIMIT_BACKEND=postgres` on the API Space whenever more than one API process serves traffic. A second Space with the same image and the same `DATABASE_URL` is a second replica. The default `memory` backend counts per process, so two replicas would each allow the full rate.
2. The migration creates `rate_limit_buckets` and locks it down (RLS on, `anon` and `authenticated` revoked). Nothing else to do.
3. Settings: `RATE_LIMIT_TIMEOUT_S` (default `5.0`, sized for a database about 250 ms away) is the longest a check may take. If the database is slow or unreachable the request gets `503 rate_limiter_unavailable` with `Retry-After: 1`; it is never let through unchecked. A check that times out after it has started can still spend a token. With the `postgres` backend the API opens one database connection at start-up (a failure only logs a warning; start-up continues).
   Load test before relying on it. The limiter runs its checks on four worker threads, so the checks per second are bounded at roughly 4 divided by the round-trip time (about 16 per second at 250 ms). This is an estimate, not a measurement.
4. Replica clocks are assumed to be in sync (NTP). Hugging Face Spaces and Docker hosts are.
5. Two Spaces that start at the same moment both run `alembic upgrade head`. Start the first Space, wait until its `/health` answers, then start the second.
6. Locally, `make replicas` starts `db`, `api` and `api-b` (ports 8000 and 8002) with `RATE_LIMIT_BACKEND=postgres`.

### 7.3 Image detector Space

1. Create a second Docker Space (CPU basic). A Space is public unless you make it private, and a public image Space can be called by anyone, so `DETECTOR_SHARED_TOKEN` must be set on it; without the token the server accepts any caller. (Keep it public with the token: a private Space would also demand a Hugging Face token on every call, which the API does not send.)
2. In GitHub → Settings → Secrets and variables → Actions add the repository variable `HF_IMAGE_SPACE=<owner>/<image-space-name>`. The `image-space` job in `.github/workflows/deploy-api.yml` then pushes `apps/api` with `Dockerfile.image` as its `Dockerfile` and `infra/hf-space-image/README.md`, after every green CI run on `main` or on manual dispatch. It uses the same `HF_TOKEN` secret (write access) as the API Space; give that token write access to this Space too.
3. Image Space variables and secrets:

| name | kind | value |
| --- | --- | --- |
| `TEXT_DETECTOR` | variable | `onnx` |
| `IMAGE_DETECTOR` | variable | `clip` |
| `HF_MODEL_REPO` | variable | `<owner>/moderation-artifacts` |
| `HF_TOKEN` | secret | read token for the artifacts repo |
| `DETECTOR_SHARED_TOKEN` | secret | a long random string, for example `openssl rand -hex 32` |

4. Wait for the Space to show `RUNNING`, then:

        curl https://<owner>-<image-space-name>.hf.space/health

   Expect `"status": "ok"`.
5. On the API Space set:

| name | kind | value |
| --- | --- | --- |
| `IMAGE_DETECTOR_URL` | variable | `https://<owner>-<image-space-name>.hf.space` |
| `DETECTOR_SHARED_TOKEN` | secret | the same value as on the image Space |
| `IMAGE_DETECTOR` | variable | `none` |
| `REQUIRE_DETECTORS` | variable | `text` |

   Why `text` and not `text,image`: with `text,image`, a remote outage makes the API's `/health` answer 503 although text moderation still works, and the Space may be restarted for it. With `text` the API stays up and image requests answer 503 `detector_unavailable` while the image Space is down.
6. Check the API: `curl https://<owner>-<space-name>.hf.space/health` shows `"image": "ok"` inside `detectors`. Then send one image through the console playground. Do this before step 7.
7. Only after step 6 works, remove the `WITH_IMAGE=1` build from the API Space: today `.github/workflows/deploy-api.yml` contains the unconditional line `sed -i 's/^ARG WITH_IMAGE=0/ARG WITH_IMAGE=1/' space/Dockerfile` in its prepare step. Delete that line and commit the change to `main`; the next deploy builds the API without torch. Until that deploy is done, the API Space image still contains the local image stack, so you can fall back at any time by unsetting `IMAGE_DETECTOR_URL` and setting `IMAGE_DETECTOR=clip`.
8. With `ENFORCE_ACTIVE_VERSION=true`: a remote image detector that is down when the API starts is skipped with a warning (text keeps serving). One that is up must report the same version as the active `image` row in `model_versions`, or the API refuses to start.
9. Locally, `make image-detector` starts the `image-detector` container on port 8001. It mounts `./artifacts` read-only, so with `IMAGE_DETECTOR=clip` (the compose default) `artifacts/image` (and `artifacts/text` for `TEXT_DETECTOR=onnx`) must already be in `./artifacts`. Then start the API with `IMAGE_DETECTOR_URL=http://image-detector:8001` (and the same `DETECTOR_SHARED_TOKEN` if you set one).

### 7.4 Usage rollup

1. `.github/workflows/usage-rollup.yml` uses the `DATABASE_URL` repository secret (added in Phase 3). It runs nightly at 00:27 UTC.
2. Run it once by hand from the Actions tab (usage-rollup → Run workflow). Then `GET /v1/usage` with a key returns the same days as before.
3. By hand: `make rollup-usage` with `DATABASE_URL` set. To redo one finished day: `cd apps/api && python -m moderation_api.cli rollup-usage --date YYYY-MM-DD`. A date of today or later is refused. If days before that date are missing, they are filled first.

### 7.5 Monitoring

1. Local: `make obs` starts Prometheus on `localhost:9090` and Grafana on `localhost:3001` (user `admin`, password `GRAFANA_ADMIN_PASSWORD` or `admin`). Prometheus scrapes `api:8000` and `api-b:8000`, so start the API first (`make up` starts only `db`; use `docker compose -f infra/docker-compose.yml up -d db api` or `make replicas`).
2. To watch the deployed API: copy `infra/prometheus/prometheus.space.yml`, replace the placeholder in `targets` with the API Space host (no scheme, for example `<owner>-<space-name>.hf.space`), and start with `PROMETHEUS_CONFIG=prometheus.space.yml make obs`. The `PROMETHEUS_CONFIG` value is a file name inside `infra/prometheus/`, so save your copy there (do not commit the real host if you prefer to keep it private).
3. `/metrics` is not behind an API key. It shows counts, latencies, label names and model version names; no keys, ids or text.
4. For the drift panel against Supabase, create a read-only role and an RLS policy in the Supabase SQL editor. The table has RLS on and no policies, so a non-owner role sees no rows without the policy (the Phase 6 migration already enabled RLS and revoked `anon` and `authenticated` on its three tables, so the SQL block in section 2 is not needed for them):

```sql
CREATE ROLE grafana_reader LOGIN PASSWORD '<choose one>';
GRANT USAGE ON SCHEMA public TO grafana_reader;
GRANT SELECT ON public.metrics_history TO grafana_reader;
CREATE POLICY grafana_reader_select ON public.metrics_history FOR SELECT TO grafana_reader USING (true);
```

5. Start Grafana with these variables in the environment of `make obs`: `GRAFANA_DB_HOST=<pooler host>:<port>`, `GRAFANA_DB_NAME=postgres`, `GRAFANA_DB_USER=grafana_reader` (plus the pooler's user suffix if it uses one), `GRAFANA_DB_PASSWORD=<the password above>`, `GRAFANA_DB_SSLMODE=require`.
6. Alerts: in Grafana → Alerting → Contact points add one (for example email; this needs SMTP settings in Grafana) and route the `Moderation` folder to it. The three rules are text p95 latency above 500 ms, error rate above 2 %, and neutral share moved more than 15 points from its 7-day mean. The neutral-drift rule can be noisy until Prometheus has 7 days of history (retention is 15 days).
7. A hosted Grafana or Prometheus works the same way with `infra/grafana/moderation.json`, `infra/grafana/provisioning/` and `infra/prometheus/` imported; the choice of host is the owner's.

### 7.6 Weekly drift sample

Every week, on the same weekday. `DATABASE_URL` is the production pooler URI (section 2) with the `postgresql+psycopg://` scheme.

1. `DATABASE_URL=<prod> make drift-sample`. This writes `data/drift/<date>/to_label.csv`, `predictions.jsonl` and `meta.json`. It refuses to overwrite a `to_label.csv` that already exists (it may hold labels); `python -m moderation_ml.eval.drift sample --out-root ../data/drift --force` from `ml/` overrides that.
2. Open `data/drift/<date>/to_label.csv` and fill `gold_label` without looking at the model's output (`skip` for unusable rows).
3. `DATABASE_URL=<prod> make drift-record DATE=<date>` (the date as `YYYY-MM-DD`, the folder name).
4. `DATABASE_URL=<prod> make drift-history` prints the series. Never commit `data/drift/`.
5. After four weeks the drift panel shows four points.

### 7.7 GPU demonstration (once)

On a GPU host of your choice (Modal, RunPod, HF Spaces GPU or similar; it may be paid):

1. Build, with the CUDA wheel index that matches the host driver (from pytorch.org):

        docker build -f apps/api/Dockerfile.image --build-arg TORCH_INDEX=<CUDA wheel index> -t moderation-image-gpu apps/api

2. Run it with `--gpus all` (or the host's equivalent), port 8001, and the environment `IMAGE_DEVICE=cuda`, `TEXT_DETECTOR=onnx`, `IMAGE_DETECTOR=clip`, `HF_MODEL_REPO`, `HF_TOKEN`, `DETECTOR_SHARED_TOKEN`.
3. Check `curl http://<host>:8001/health` shows `"device": "cuda"`.
4. Point a local API at it (`IMAGE_DETECTOR_URL=<gpu host url>`, same `DETECTOR_SHARED_TOKEN`) and run `infra/k6/image.js` as described in `infra/k6/README.md`.
5. Save the summary as `infra/k6/results/<date>-gpu/image.json`, record p50/p95 and the host type in `docs/phase-reports/phase6.md`, then tear the host down.
