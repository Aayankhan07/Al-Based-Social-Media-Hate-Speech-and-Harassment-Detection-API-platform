import { expect, test } from "@playwright/test";
import { signIn } from "./session";

test("create, show once, revoke an API key", async ({ page }) => {
  page.on("dialog", (d) => d.accept());
  await signIn(page, "/keys", "u_keys");
  await page.getByRole("button", { name: "Create key" }).click();
  await page.getByLabel("Name").fill("e2e key");
  await page.getByRole("button", { name: "Create", exact: true }).click();
  await expect(page.getByTestId("new-key")).toContainText("mk_test_");
  await page.getByRole("button", { name: "Done" }).click();
  await expect(page.getByRole("cell", { name: "e2e key" })).toBeVisible();
  await page.getByRole("button", { name: "Revoke" }).click();
  await expect(page.getByText("revoked")).toBeVisible();
});
