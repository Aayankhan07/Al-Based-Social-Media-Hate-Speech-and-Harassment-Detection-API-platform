import { expect, test } from "@playwright/test";
import { signIn } from "./session";

test("moderate a thread and see the abuse graph", async ({ page }) => {
  await signIn(page, "/keys", "u_thread");
  await page.getByRole("button", { name: "Create key" }).click();
  await page.getByLabel("Name").fill("threads");
  await page.getByRole("button", { name: "Create", exact: true }).click();
  const key = (await page.getByTestId("new-key").textContent())!.trim();
  await page.getByRole("button", { name: "Done" }).click();

  await page.goto("/playground");
  await page.getByLabel("API key").fill(key);
  await page.getByRole("tab", { name: "Thread" }).click();
  await page
    .getByLabel("Thread messages")
    .fill(
      [
        "u1: hello everyone",
        "u2 > m1: you stubharass",
        "u3: nice weather",
        "u2 > m1: stubharass again",
        "u2 > m1: still stubharass",
      ].join("\n"),
    );
  await page.getByRole("button", { name: "Moderate thread" }).click();
  await expect(page.getByTestId("thread-pattern")).toHaveText("repeated_targeting");
  await expect(page.getByTestId("thread-offenders")).toHaveText("u2");
  await expect(page.getByTestId("thread-targets")).toHaveText("u1");
  await expect(page.getByTestId("graph-node")).toHaveCount(3);
  await expect(
    page.locator('[data-testid="graph-edge"][data-source="u2"][data-target="u1"]'),
  ).toHaveCount(1);
  await expect(page.getByTestId("message-label")).toHaveCount(5);
});
