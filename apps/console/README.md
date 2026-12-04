# Developer console

Next.js 16 app (App Router, Tailwind, shadcn/ui on Base UI). Talks only to the public API.

## Run locally

    cp .env.example .env.local      # set NEXT_PUBLIC_API_BASE_URL and the Supabase values
    npm install
    npm run dev                     # http://localhost:3000

The API must allow the console origin (`CORS_ORIGINS`) and know the Supabase JWT secret (`SUPABASE_JWT_SECRET`).

## Tests

    npm run lint && npm run typecheck
    npx vitest run                  # unit tests (src/**/*.test.ts)
    E2E_PYTHON=<python with apps/api installed> npx playwright test

Playwright starts the API (stub detector, throwaway SQLite, test JWT secret) on :8100 and the console in E2E mode on :3100. E2E mode (`NEXT_PUBLIC_E2E=1`) replaces Supabase sign-in with `/e2e/session?token=<jwt>`; never set it in a real deployment.

## Docker

    docker compose -f ../../infra/docker-compose.yml up -d --build console   # http://localhost:3000

`NEXT_PUBLIC_*` values are inlined at build time; pass them as build args (see `infra/docker-compose.yml`).

## Vercel

Import the repo, set the root directory to `apps/console`, and set `NEXT_PUBLIC_API_BASE_URL`, `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`. No `vercel.json` is needed.
