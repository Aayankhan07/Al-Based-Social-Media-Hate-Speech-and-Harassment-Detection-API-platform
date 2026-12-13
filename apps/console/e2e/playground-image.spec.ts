import { expect, test } from "@playwright/test";
import { signIn } from "./session";

// 1×1 transparent PNG
const PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
  "base64",
);

test("moderate an image and see the region overlay", async ({ page }) => {
  await signIn(page, "/playground", "u_img");
  // The playground connects with an auto-created test key; nothing is pasted.
  await expect(page.getByTestId("playground-key-status")).toContainText("Connected");
  await page.getByRole("tab", { name: "Image" }).click();
  await page
    .getByLabel("Image file")
    .setInputFiles({ name: "m.png", mimeType: "image/png", buffer: PNG });
  await page.getByLabel("Caption").fill("you stubhate");
  await page.getByRole("button", { name: "Moderate image" }).click();
  await expect(page.getByTestId("label-badge")).toHaveText("hate");
  await expect(page.getByTestId("region")).toHaveCount(1);
  await expect(page.getByTestId("highlighted").locator("mark")).toHaveText("stubhate");

  // choosing another file clears the stale result until Moderate is pressed again
  await page
    .getByLabel("Image file")
    .setInputFiles({ name: "n.png", mimeType: "image/png", buffer: PNG });
  await expect(page.getByTestId("region")).toHaveCount(0);
  await page.getByRole("button", { name: "Moderate image" }).click();
  await expect(page.getByTestId("region")).toHaveCount(1);
});
