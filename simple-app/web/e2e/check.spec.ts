import { expect, test } from "@playwright/test";

// 1×1 transparent PNG
const PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
  "base64",
);
const png = { name: "m.png", mimeType: "image/png", buffer: PNG };

test("check a text", async ({ page }) => {
  await page.goto("/");
  const button = page.getByRole("button", { name: "Check", exact: true });
  await expect(button).toBeDisabled();
  await page.getByLabel("Text").fill("have a nice day");
  await button.click();
  await expect(page.getByTestId("result")).toContainText("Safe");
  await expect(page.getByTestId("result")).toContainText("English");

  // Editing removes the old answer.
  await page.getByLabel("Text").fill("you stubhate");
  await expect(page.getByTestId("result")).toHaveCount(0);
  await button.click();
  await expect(page.getByTestId("result")).toContainText("Hate speech");
});

test("check an image, then remove it", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Image", { exact: true }).setInputFiles(png);
  await page.getByRole("button", { name: "Check", exact: true }).click();
  await expect(page.getByTestId("result")).toContainText("None found");
  await page.getByRole("button", { name: "Remove image" }).click();
  await expect(page.getByTestId("result")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Check", exact: true })).toBeDisabled();
});

test("a wrong file gets a clear message", async ({ page }) => {
  await page.goto("/");
  await page
    .getByLabel("Image", { exact: true })
    .setInputFiles({ name: "a.pdf", mimeType: "application/pdf", buffer: PNG });
  await expect(page.getByText("Please use a PNG, JPEG or WEBP image.")).toBeVisible();
});
