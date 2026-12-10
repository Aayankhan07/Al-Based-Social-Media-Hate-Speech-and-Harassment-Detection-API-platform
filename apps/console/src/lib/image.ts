import { apiFetch } from "@/lib/api";
import type { ImageModerationResponse, Region } from "@/lib/types";

const pct = (v: number) => `${Math.round(v * 1000) / 10}%`;

/** CSS box for a region given as fractions of the image's width and height. */
export function regionStyle(r: Region) {
  return { left: pct(r.x), top: pct(r.y), width: pct(r.w), height: pct(r.h) };
}

/** The text the API's spans point into: OCR text, then the caption (empty parts dropped). */
export function spanText(ocr: string, caption: string): string {
  return [ocr, caption].filter(Boolean).join(" ");
}

export function moderateImage(file: Blob, caption: string, language: string, key: string) {
  const form = new FormData();
  form.append("image", file);
  if (caption) form.append("caption", caption);
  form.append("language", language);
  return apiFetch<ImageModerationResponse>(
    "/v1/moderate/image",
    { method: "POST", body: form },
    key,
  );
}

/** True while the preview URL captured at submit time is still the selected one. */
export function isCurrentPreview(current: string | null, captured: string): boolean {
  return current === captured;
}
