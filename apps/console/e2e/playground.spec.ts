import { expect, test } from "@playwright/test";
import { signIn } from "./session";

test("moderate text in the playground and see the highlighted span", async ({ page }) => {
  await signIn(page, "/keys", "u_play");
  await page.getByRole("button", { name: "Create key" }).click();
  await page.getByLabel("Name").fill("playground");
  await page.getByRole("button", { name: "Create", exact: true }).click();
  const key = (await page.getByTestId("new-key").textContent())!.trim();
  await page.getByRole("button", { name: "Done" }).click();

  await page.goto("/playground");
  await page.getByLabel("API key").fill(key);
  await page.getByRole("textbox", { name: "Text" }).fill("you stubhate people");
  await page.getByRole("button", { name: "Moderate" }).click();
  await expect(page.getByTestId("label-badge")).toHaveText("hate");
  await expect(page.getByTestId("highlighted").locator("mark")).toHaveText("stubhate");

  await page.getByRole("button", { name: "Report wrong label" }).click();
  await page.getByRole("button", { name: "Send" }).click();
  await expect(page.getByText("Thanks, sent for review")).toBeVisible();
});
