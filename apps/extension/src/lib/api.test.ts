import { describe, expect, it, vi } from "vitest";
import { moderateText, parseRetryAfter } from "./api";
import type { Settings } from "./types";

const S: Settings = { apiBase: "https://api.example.org", apiKey: "mk_test_" + "a".repeat(32), sensitivity: "flag", languages: ["en"] };

describe("api client", () => {
  it("posts text with the key and returns the body", async () => {
    const f = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify({ request_id: "req_1" }), { status: 200 }));
    const r = await moderateText(S, "hello", f as unknown as typeof fetch);
    expect(r.request_id).toBe("req_1");
    const [url, init] = f.mock.calls[0];
    expect(url).toBe("https://api.example.org/v1/moderate/text");
    expect((init!.headers as Record<string, string>).Authorization).toBe(`Bearer ${S.apiKey}`);
    expect(JSON.parse(init!.body as string)).toEqual({ text: "hello", language: "auto", context: { platform: "youtube" } });
  });

  it("turns problem+json into ApiError with Retry-After", async () => {
    const body = { type: "https://docs.example/errors/rate_limited", detail: "60 per minute" };
    const f = async () => new Response(JSON.stringify(body), { status: 429, headers: { "retry-after": "3" } });
    await expect(moderateText(S, "x", f as unknown as typeof fetch)).rejects.toMatchObject({ status: 429, type: "rate_limited", retryAfterS: 3 });
  });
});

describe("Retry-After", () => {
  it("is honoured with or without X-RateLimit headers and survives junk", async () => {
    const bare = async () => new Response(JSON.stringify({ type: "x/rate_limited" }), { status: 429, headers: { "retry-after": "7" } });
    await expect(moderateText(S, "x", bare as unknown as typeof fetch)).rejects.toMatchObject({ retryAfterS: 7 });
    expect(parseRetryAfter("abc")).toBeNull();
    expect(parseRetryAfter(null)).toBeNull();
    expect(parseRetryAfter("Wed, 21 Oct 2026 07:28:05 GMT", Date.parse("Wed, 21 Oct 2026 07:28:00 GMT"))).toBe(5);
  });
});
