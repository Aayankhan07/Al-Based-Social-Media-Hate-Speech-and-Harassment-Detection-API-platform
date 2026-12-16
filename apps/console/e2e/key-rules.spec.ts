import { expect, test } from "@playwright/test";
import { signIn } from "./session";

test("a blocked word set on the Keys page flags text in the playground", async ({ page }) => {
  await signIn(page, "/keys", "u_key_rules");
  await page.getByRole("button", { name: "Create key" }).click();
  await page.getByLabel("Name").fill("rules key");
  await page.getByRole("button", { name: "Create", exact: true }).click();
  const key = (await page.getByTestId("new-key").textContent()) ?? "";
  await page.getByRole("button", { name: "Done" }).click();

  const row = page.getByRole("row", { name: /rules key/ });
  await row.getByRole("button", { name: "Rules" }).click();
  await page.getByLabel("Strictness").selectOption("high");
  await page.getByLabel("Always flag these words").fill("bewakoof");
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByText("Rules saved")).toBeVisible();
  await row.getByRole("button", { name: "Rules" }).click();
  await expect(page.getByLabel("Always flag these words")).toHaveValue("bewakoof");
  await expect(page.getByLabel("Strictness")).toHaveValue("high");
  await page.keyboard.press("Escape");

  await page.goto("/playground");
  const another = page.getByRole("button", { name: "Use another key" });
  const paste = page.getByLabel("API key");
  await expect(another.or(paste)).toBeVisible();
  if (await another.isVisible()) await another.click();
  await paste.fill(key.trim());
  await page.locator("#text").fill("tum bewakoof ho");
  await page.getByRole("button", { name: "Moderate", exact: true }).click();
  await expect(page.getByTestId("rule-note")).toContainText("bewakoof");
  await expect(page.getByTestId("posting-warning")).toBeVisible();
});
