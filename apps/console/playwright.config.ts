import { defineConfig, devices } from "@playwright/test";
import os from "node:os";
import path from "node:path";

const dbFile = path.join(os.tmpdir(), `console-e2e-${process.pid}.db`).replaceAll("\\", "/");
const py = process.env.E2E_PYTHON ?? "python";

export default defineConfig({
  testDir: "e2e",
  fullyParallel: false,
  workers: 1,
  use: { baseURL: "http://localhost:3100", ...devices["Desktop Chrome"] },
  webServer: [
    {
      // API with the stub detector, a throwaway SQLite DB and the test JWT secret.
      command: `"${py}" -m alembic upgrade head && "${py}" ../console/e2e/seed_governance.py && "${py}" -m uvicorn moderation_api.main:app --port 8100`,
      cwd: "../api",
      url: "http://localhost:8100/health",
      env: {
        DATABASE_URL: `sqlite:///${dbFile}`,
        TEXT_DETECTOR: "stub",
        IMAGE_DETECTOR: "stub",
        THREAD_DETECTOR: "stub",
        SUPABASE_JWT_SECRET: "test-secret",
        CORS_ORIGINS: "http://localhost:3100",
        REVIEW_SAMPLE_RATE: "0",
        // The browser tests send many requests from one address: keep the per-address limit off.
        IP_RATE_LIMIT_PER_MIN: "0",
      },
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      command:
        "npm run build && node scripts/prepare-standalone.mjs && node .next/standalone/server.js",
      url: "http://localhost:3100",
      env: {
        NEXT_PUBLIC_E2E: "1",
        NEXT_PUBLIC_API_BASE_URL: "http://localhost:8100",
        PORT: "3100",
        HOSTNAME: "localhost",
      },
      reuseExistingServer: false,
      timeout: 300_000,
    },
  ],
});
