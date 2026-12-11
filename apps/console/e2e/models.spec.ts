import { expect, test } from "@playwright/test";
import { signIn } from "./session";

test("admin starts a shadow, reads the report and is blocked from activating", async ({ page }) => {
  page.on("dialog", (d) => d.accept());
  await signIn(page, "/admin/models", "u_review");
  const status = page.getByTestId("status-text-stub-0.0.2");
  await expect(status).toHaveText("candidate");
  const row = page.getByRole("row", { name: /text-stub-0\.0\.2/ });
  await row.getByRole("button", { name: "Start shadow" }).click();
  await expect(status).toHaveText("shadow");

  await row.getByRole("button", { name: "Activate" }).click();
  await expect(page.getByText("0 shadow predictions; need at least 1000")).toBeVisible();
  await expect(status).toHaveText("shadow");

  await page.getByRole("link", { name: "text-stub-0.0.2" }).click();
  await expect(page.getByTestId("shadow-gates")).toContainText("0 shadow predictions (need 1000)");
});
