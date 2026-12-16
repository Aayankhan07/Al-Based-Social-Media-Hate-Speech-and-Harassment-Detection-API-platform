import { expect, test } from "@playwright/test";

// Fixture values for rendering only; not results.
const FIXTURE = {
  models: [
    {
      detector: "text",
      model_version: "text-xlmr-fixture",
      activated_at: "2026-12-10T00:00:00Z",
      metrics: {
        overall: { macro_f1: 0.5, n: 10 },
        per_language: {
          en: { macro_f1: 0.61, n: 4 },
          ur: { macro_f1: 0.42, n: 3 },
          "ur-Latn": { macro_f1: 0.55, n: 3 },
        },
        confusion: [
          [1, 0, 0, 0],
          [0, 1, 0, 0],
          [0, 0, 1, 0],
          [0, 0, 0, 1],
        ],
        latency_cpu_ms: { p50: 20, p95: 40 },
        benchmark: {
          date: "2026-12-10",
          systems: {
            ours: {
              system: "ours",
              hardware: "laptop CPU",
              macro_f1: { overall: 0.5, en: 0.61, ur: 0.42, "ur-Latn": 0.55 },
              identity_fpr: 0.02,
              adversarial_mean_drop: 5,
              latency_ms: { median: 20, n: 10 },
              cost_per_1k_usd: null,
              subset: "stratified sample",
              n_items: 100,
              n_items_total: 900,
            },
          },
          caveat: "The LLM guards are zero-shot on our taxonomy.",
        },
      },
    },
    // Partial metrics, like the image detector: no overall, robustness, bias or benchmark.
    { detector: "image", model_version: "image-fixture", activated_at: null, metrics: {} },
  ],
};

test("evaluation page renders the active model card", async ({ page }) => {
  await page.route("**/v1/models/active", (route) => route.fulfill({ json: FIXTURE }));
  await page.goto("/evaluation");
  await expect(page.getByRole("heading", { name: /text-xlmr-fixture/ })).toBeVisible();
  const text = page.getByTestId("per-language").first();
  await expect(text).toContainText("0.61");
  await expect(page.getByTestId("robustness").first()).toContainText("Pending");
  await expect(page.getByTestId("benchmark").first()).toContainText("Llama Guard 3 8B");
  await expect(page.getByTestId("benchmark").first()).toContainText("laptop CPU");
  await expect(page.getByTestId("benchmark").first()).toContainText("zero-shot");
  await expect(page.getByTestId("benchmark-subset")).toContainText("100 of 900");
  // The partial image entry renders as pending and does not crash.
  await expect(page.getByRole("heading", { name: /image-fixture/ })).toBeVisible();
  await expect(page.getByTestId("benchmark").nth(1)).toContainText("Pending");
});

test("evaluation page shows an error when the API is unreachable", async ({ page }) => {
  await page.route("**/v1/models/active", (route) => route.abort());
  await page.goto("/evaluation");
  // Next.js adds its own empty role="alert" route announcer, so match by text.
  await expect(
    page.getByRole("alert").filter({ hasText: "Could not load the model card" }),
  ).toBeVisible();
});

test("evaluation page reads the live API", async ({ page }) => {
  await page.goto("/evaluation");
  // active version seeded by e2e/seed_governance.py (Phase 3)
  await expect(page.getByText("text-stub-0.0.1")).toBeVisible();
});
