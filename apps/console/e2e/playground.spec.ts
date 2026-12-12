import { expect, test } from "@playwright/test";
import { signIn } from "./session";

test("moderate text in the playground and see the highlighted span", async ({ page }) => {
  await signIn(page, "/playground", "u_play");
  // The playground connects with an auto-created test key; nothing is pasted.
  await expect(page.getByTestId("playground-key-status")).toContainText("Connected");
  await page.getByRole("textbox", { name: "Text" }).fill("you stubhate people");
  await page.getByRole("button", { name: "Moderate" }).click();
  await expect(page.getByTestId("label-badge")).toHaveText("hate");
  await expect(page.getByTestId("highlighted").locator("mark")).toHaveText("stubhate");

  await page.getByRole("button", { name: "Report wrong label" }).click();
  await page.getByRole("button", { name: "Send" }).click();
  await expect(page.getByText("Thanks, sent for review")).toBeVisible();
});

test("the playground reuses its auto key and lists it on the Keys page", async ({ page }) => {
  await signIn(page, "/playground", "u_auto");
  const status = page.getByTestId("playground-key-status");
  await expect(status).toContainText("Connected");
  const first = await status.textContent();
  await page.reload();
  await expect(status).toContainText("Connected");
  expect(await status.textContent()).toBe(first);
  await page.goto("/keys");
  await expect(page.getByRole("cell", { name: "Playground (auto)" })).toHaveCount(1);
});
