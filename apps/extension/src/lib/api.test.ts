import { describe, expect, it, vi } from "vitest";
import { ApiError, mapLimit, moderateText, parseRetryAfter, withRetry } from "./api";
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

describe("withRetry", () => {
  it("waits Retry-After seconds on 429 and tries again", async () => {
    const sleep = vi.fn(async (_ms: number) => {});
    let n = 0;
    const r = await withRetry(async () => {
      if (n++ === 0) throw new ApiError(429, "rate_limited", 2, "slow down");
      return "ok";
    }, sleep);
    expect(r).toBe("ok");
    expect(sleep).toHaveBeenCalledWith(2000);
  });

  it("gives up after 3 attempts and does not retry other errors", async () => {
    const sleep = vi.fn(async (_ms: number) => {});
    await expect(withRetry(() => Promise.reject(new ApiError(429, "rate_limited", null, "")), sleep)).rejects.toBeInstanceOf(ApiError);
    expect(sleep).toHaveBeenCalledTimes(2);
    await expect(withRetry(() => Promise.reject(new ApiError(401, "unauthorized", null, "")), sleep)).rejects.toMatchObject({ status: 401 });
    expect(sleep).toHaveBeenCalledTimes(2);
  });
});

describe("mapLimit", () => {
  it("keeps order and limits concurrency", async () => {
    let running = 0;
    let peak = 0;
    const out = await mapLimit([1, 2, 3, 4, 5], 2, async (x) => {
      running++;
      peak = Math.max(peak, running);
      await new Promise((r) => setTimeout(r, 1));
      running--;
      return x * 10;
    });
    expect(out).toEqual([10, 20, 30, 40, 50]);
    expect(peak).toBe(2);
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

  it("caps the wait at 30 seconds", async () => {
    const sleep = vi.fn(async (_ms: number) => {});
    let n = 0;
    await withRetry(async () => {
      if (n++ === 0) throw new ApiError(429, "rate_limited", 3600, "");
      return 1;
    }, sleep);
    expect(sleep).toHaveBeenCalledWith(30000);
  });
});
