import { afterEach, describe, expect, it, vi } from "vitest";
import { isCurrentPreview, moderateImage, regionStyle, spanText } from "./image";

afterEach(() => vi.unstubAllGlobals());

it("places a region as percentages of the image", () => {
  expect(regionStyle({ x: 0.1, y: 0.25, w: 0.5, h: 0.125, weight: 1 })).toEqual({
    left: "10%",
    top: "25%",
    width: "50%",
    height: "12.5%",
  });
});

it("joins OCR text and caption like the API does", () => {
  expect(spanText("you idiot", "look")).toBe("you idiot look");
  expect(spanText("", "only caption")).toBe("only caption");
  expect(spanText("only ocr", "")).toBe("only ocr");
});

it("posts multipart without a JSON content-type", async () => {
  const f = vi
    .fn<typeof fetch>()
    .mockResolvedValue(
      new Response(JSON.stringify({ request_id: "req_1", ocr_text: "" }), { status: 200 }),
    );
  vi.stubGlobal("fetch", f);
  await moderateImage(new Blob(["png"], { type: "image/png" }), "cap", "auto", "mk_test_x");
  const [url, init] = f.mock.calls[0];
  expect(String(url)).toMatch(/\/v1\/moderate\/image$/);
  expect(init?.body).toBeInstanceOf(FormData);
  const headers = init?.headers as Record<string, string>;
  expect(headers["content-type"]).toBeUndefined();
  expect(headers.Authorization).toBe("Bearer mk_test_x");
  const form = init?.body as FormData;
  expect(form.get("caption")).toBe("cap");
  expect(form.get("language")).toBe("auto");
});

describe("isCurrentPreview", () => {
  it("is true only for the same URL", () => {
    expect(isCurrentPreview("blob:a", "blob:a")).toBe(true);
    expect(isCurrentPreview("blob:b", "blob:a")).toBe(false);
    expect(isCurrentPreview(null, "blob:a")).toBe(false);
  });
});
