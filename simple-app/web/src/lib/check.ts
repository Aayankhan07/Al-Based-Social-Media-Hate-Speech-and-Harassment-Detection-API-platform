export type Verdict = "safe" | "offensive" | "harassment" | "hate" | "threat";

/** Answer of the Python checker (simple-app/server/checker.py). */
export type CheckResult = {
  verdict: Verdict;
  confidence: number | null;
  language: "en" | "ur" | "ur-Latn" | null;
  needs_person: boolean;
  /** Words found in the image; null when only text was checked. */
  words_read: string | null;
  model_version: string;
};

export const MAX_TEXT_CHARS = 10_000;
export const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
export const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"];

const VERDICTS: Record<Verdict, { title: string; meaning: string; tone: "safe" | "warn" | "bad" }> =
  {
    safe: { title: "Safe", meaning: "No harmful content was found.", tone: "safe" },
    offensive: { title: "Offensive", meaning: "Rude or insulting language.", tone: "warn" },
    harassment: { title: "Harassment", meaning: "An attack aimed at a person.", tone: "bad" },
    hate: {
      title: "Hate speech",
      meaning: "An attack on people because of who they are.",
      tone: "bad",
    },
    threat: { title: "Threat", meaning: "Words that threaten someone.", tone: "bad" },
  };

const LANGUAGES = { en: "English", ur: "Urdu", "ur-Latn": "Roman Urdu" } as const;

export function describeResult(r: CheckResult) {
  return {
    ...VERDICTS[r.verdict],
    // A model is never certain, so rounding must not show 100%.
    sure: r.confidence === null ? null : Math.min(99, Math.round(r.confidence * 100)),
    language: r.language && LANGUAGES[r.language],
  };
}

export function fileProblem(f: { type: string; size: number }): string | null {
  if (!IMAGE_TYPES.includes(f.type)) return "Please use a PNG, JPEG or WEBP image.";
  if (f.size > MAX_IMAGE_BYTES) return "The image is too big. The limit is 5 MB.";
  return null;
}

export async function runCheck(text: string, image: File | null): Promise<CheckResult> {
  const form = new FormData();
  form.append("text", text);
  if (image) form.append("image", image);
  let res: Response;
  try {
    res = await fetch("/api/check", { method: "POST", body: form });
  } catch {
    throw new Error("Could not reach the app. Is it still running?");
  }
  const body = await res.json().catch(() => null);
  if (!res.ok || !body) throw new Error(body?.error ?? "The check failed. Please try again.");
  return body as CheckResult;
}
