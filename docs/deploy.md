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
