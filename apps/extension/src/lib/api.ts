import type { Explanation, Settings, TextResult, ThreadMessageIn, ThreadResult } from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    public type: string,
    public retryAfterS: number | null,
    detail: string,
  ) {
    super(`${status} ${type}${detail ? `: ${detail}` : ""}`);
  }
}

/** Retry-After in seconds (number or HTTP date); null when absent or unreadable. Independent of X-RateLimit-*. */
export function parseRetryAfter(v: string | null, now = Date.now()): number | null {
  if (!v) return null;
  const n = Number(v);
  if (Number.isFinite(n) && n >= 0) return n;
  const t = Date.parse(v);
  return Number.isNaN(t) ? null : Math.max(0, Math.ceil((t - now) / 1000));
}

async function call<T>(s: Settings, path: string, init: RequestInit, f: typeof fetch): Promise<T> {
  const res = await f(`${s.apiBase}${path}`, {
    ...init,
    headers: { Authorization: `Bearer ${s.apiKey}`, "content-type": "application/json" },
  });
  if (!res.ok) {
    let type = "unknown";
    let detail = res.statusText;
    try {
      const p = await res.json();
      type = String(p.type ?? "").split("/").pop() || type;
      detail = p.detail ?? detail;
    } catch {
      // body is not problem+json
    }
    throw new ApiError(res.status, type, parseRetryAfter(res.headers.get("retry-after")), detail);
  }
  return (await res.json()) as T;
}

const CONTEXT = { platform: "youtube" };

export function moderateText(s: Settings, text: string, f: typeof fetch = fetch): Promise<TextResult> {
  return call(s, "/v1/moderate/text", { method: "POST", body: JSON.stringify({ text, language: "auto", context: CONTEXT }) }, f);
}

export function moderateThread(s: Settings, messages: ThreadMessageIn[], f: typeof fetch = fetch): Promise<ThreadResult> {
  return call(s, "/v1/moderate/thread", { method: "POST", body: JSON.stringify({ messages, language: "auto", context: CONTEXT }) }, f);
}

export function getExplanation(
  s: Settings,
  requestId: string,
  f: typeof fetch = fetch,
): Promise<{ status: string; explanation: Explanation }> {
  return call(s, `/v1/requests/${encodeURIComponent(requestId)}/explanation`, { method: "GET" }, f);
}
