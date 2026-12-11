import { expect, test } from "@playwright/test";
import { signIn, testJwt } from "./session";

const API = "http://localhost:8100";

test("reviewer overturns a flagged item", async ({ page, request }) => {
  const jwt = { Authorization: `Bearer ${testJwt("u_review")}` };
  const key = (
    await (
      await request.post(`${API}/v1/keys`, { headers: jwt, data: { name: "review-e2e" } })
    ).json()
  ).key;
  const marker = `stubhate review-e2e ${Date.now()}`;
  const mod = await request.post(`${API}/v1/moderate/text`, {
    headers: { Authorization: `Bearer ${key}` },
    data: { text: marker },
  });
  expect(mod.ok()).toBeTruthy();

  await signIn(page, "/review", "u_review");
  await expect(page.getByTestId("review-stats")).toContainText("κ");
  const card = page.getByTestId("review-item");
  // Earlier specs (playground) also queue items; skip until ours is on top.
  for (let i = 0; i < 20; i++) {
    await expect(card).toBeVisible();
    if ((await page.getByTestId("review-input").textContent())?.includes(marker)) break;
    const id = await card.getAttribute("data-item-id");
    await page.getByRole("button", { name: "Skip" }).click();
    await expect(card).not.toHaveAttribute("data-item-id", id ?? "");
  }
  await expect(page.getByTestId("review-input")).toContainText(marker);
  const ourId = await card.getAttribute("data-item-id");
  await page.getByRole("button", { name: "Overturn" }).click();
  await page.getByLabel("Correct label").selectOption("neutral");
  await page.getByRole("button", { name: "Submit overturn" }).click();
  // Assert on the outcome (our card is gone), not on stacked "Saved" toasts.
  await expect(page.locator(`[data-testid="review-item"][data-item-id="${ourId}"]`)).toHaveCount(0);

  const stats = await (await request.get(`${API}/v1/review/stats`, { headers: jwt })).json();
  expect(stats.overturned).toBeGreaterThanOrEqual(1);
});
