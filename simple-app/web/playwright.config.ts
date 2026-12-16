import { defineConfig, devices } from "@playwright/test";

const py = process.env.E2E_PYTHON ?? "python";

export default defineConfig({
  testDir: "e2e",
  workers: 1,
  use: { baseURL: "http://localhost:3210", ...devices["Desktop Chrome"] },
  webServer: [
    {
      command: `"${py}" -m uvicorn checker:create_app --factory --host 127.0.0.1 --port 8210`,
      cwd: "../server",
      url: "http://127.0.0.1:8210/health",
      env: { CHECKER_STUB: "1" },
      timeout: 60_000,
    },
    {
      command: "npm run build && npx next start -p 3210",
      url: "http://localhost:3210",
      env: { CHECKER_URL: "http://127.0.0.1:8210" },
      timeout: 300_000,
    },
  ],
});
