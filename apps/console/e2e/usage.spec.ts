import { expect, test } from "@playwright/test";
import { signIn } from "./session";

test("usage page shows today's requests by label", async ({ page, request }) => {
  await signIn(page, "/keys", "u_usage");
  await page.getByRole("button", { name: "Create key" }).click();
  await page.getByLabel("Name").fill("usage");
  await page.getByRole("button", { name: "Create", exact: true }).click();
  const key = (await page.getByTestId("new-key").textContent())!.trim();
  await page.getByRole("button", { name: "Done" }).click();

  for (const text of ["hello", "stubhate", "stuboffend"]) {
    const r = await request.post("http://localhost:8100/v1/moderate/text", {
      headers: { Authorization: `Bearer ${key}` },
      data: { text },
    });
    expect(r.ok()).toBeTruthy();
  }

  await page.goto("/usage");
  await page.getByLabel("API key").fill(key);
  await page.getByRole("button", { name: "Show usage" }).click();
  await expect(page.getByText("requests by")).toBeVisible();
  await expect(page.locator(".recharts-bar-rectangle").first()).toBeVisible();
  await page.screenshot({ path: "test-results/usage-chart.png", fullPage: true });
  await page.getByRole("button", { name: "Show table" }).click();
  const today = new Date().toISOString().slice(0, 10);
  await expect(page.getByRole("row", { name: new RegExp(today) })).toContainText("1");
});
