import { describe, expect, it, vi } from "vitest";
import { handle, isMsg, isTrustedSender, type Deps } from "./handler";
import { RequestQueue } from "./queue";
import type { ExplainReply, ModerateReply, Settings } from "./types";

const S: Settings = { apiBase: "https://api.example.org", apiKey: "mk_test_" + "a".repeat(32), sensitivity: "flag", languages: ["en", "ur-Latn"] };

const json = (body: unknown, status = 200, headers: Record<string, string> = {}) => new Response(JSON.stringify(body), { status, headers });

function textResult(id: string, action: string, lang = "en", method = "pending") {
  return {
    request_id: id,
    model_version: "text-stub-0.0.1",
    language_detected: lang,
    decision: { label: action === "allow" ? "neutral" : "hate", severity: "high", recommended_action: action, confidence: 0.9 },
    explanation: { method, spans: [] },
  };
}

function deps(route: (url: string, init?: RequestInit) => Response, settings: Partial<Settings> = S) {
  const calls: string[] = [];
  let t = 0;
  const sleep = vi.fn(async (ms: number) => {
    t += ms;
  });
  const d: Deps = {
    settings: async () => settings,
    sleep,
    queue: new RequestQueue({ sleep, now: () => t }),
    fetch: (async (url: string, init?: RequestInit) => {
      calls.push(`${init?.method ?? "GET"} ${url}`);
      return route(url, init);
    }) as unknown as typeof fetch,
  };
  return { d, calls };
}

const bodyText = (init?: RequestInit) => JSON.parse(init!.body as string).text as string;

describe("handle", () => {
  it("moderates each item and decides blur", async () => {
    const { d } = deps((_u, init) => json(textResult(`req_${bodyText(init)}`, bodyText(init) === "bad" ? "remove" : "allow")));
    const r = (await handle({ type: "moderate", items: [{ id: "c1", text: "bad" }, { id: "c2", text: "fine" }] }, d)) as ModerateReply;
    expect(r.verdicts.c1).toMatchObject({ blur: true, label: "hate", action: "remove", requestId: "req_bad", explainable: true });
    expect(r.verdicts.c2.blur).toBe(false);
    expect(r.error).toBeUndefined();
  });

  it("does not blur a language the user did not choose", async () => {
    const { d } = deps(() => json(textResult("req_1", "remove", "ur")));
    const r = (await handle({ type: "moderate", items: [{ id: "c1", text: "x" }] }, d)) as ModerateReply;
    expect(r.verdicts.c1.blur).toBe(false);
  });

  it("reports missing settings without calling the API", async () => {
    const { d, calls } = deps(() => json({}), { apiBase: "", apiKey: "" });
    const r = (await handle({ type: "moderate", items: [{ id: "c1", text: "x" }] }, d)) as ModerateReply;
    expect(r).toEqual({ verdicts: {}, error: "Open the extension options and set the API URL and key." });
    expect(calls).toEqual([]);
  });

  it("reports failed items and keeps the others", async () => {
    const { d } = deps((_u, init) =>
      bodyText(init) === "boom" ? json({ type: "x/internal_error", detail: "" }, 500) : json(textResult("req_ok", "flag")),
    );
    const r = (await handle({ type: "moderate", items: [{ id: "a", text: "boom" }, { id: "b", text: "ok" }] }, d)) as ModerateReply;
    expect(Object.keys(r.verdicts)).toEqual(["b"]);
    expect(r.error).toContain("500");
  });

  it("uses the thread endpoint and falls back to single texts when it is unavailable", async () => {
    const thread = {
      type: "moderate_thread" as const,
      messages: [
        { id: "m1", author_id: "a1", text: "top", reply_to: null },
        { id: "m2", author_id: "a2", text: "bad", reply_to: "m1" },
      ],
    };
    const ok = deps(() =>
      json({
        request_id: "req_t",
        model_version: "thread-v1",
        messages: thread.messages.map((m) => ({
          id: m.id,
          language_detected: "en",
          decision: textResult("", m.text === "bad" ? "limit" : "allow").decision,
          explanation: { method: "occlusion", spans: [] },
        })),
      }),
    );
    const r1 = (await handle(thread, ok.d)) as ModerateReply;
    expect(ok.calls).toEqual(["POST https://api.example.org/v1/moderate/thread"]);
    expect(r1.verdicts.m2).toMatchObject({ blur: true, requestId: "req_t", explainable: false });

    const down = deps((url, init) =>
      url.endsWith("/thread")
        ? json({ type: "x/detector_unavailable", detail: "" }, 503)
        : json(textResult("req_s", bodyText(init) === "bad" ? "limit" : "allow")),
    );
    const r2 = (await handle(thread, down.d)) as ModerateReply;
    expect(down.calls.filter((c) => c.endsWith("/v1/moderate/text"))).toHaveLength(2);
    expect(r2.verdicts.m2.blur).toBe(true);
  });

  it("polls the explanation until it is ready", async () => {
    let n = 0;
    const { d, calls } = deps(() =>
      n++ === 0
        ? json({ request_id: "req_1", model_version: "v", status: "pending", explanation: { method: "pending", spans: [] } })
        : json({ request_id: "req_1", model_version: "v", status: "ready", explanation: { method: "occlusion", spans: [{ start: 0, end: 3, text: "bad", weight: 0.7 }] } }),
    );
    const r = (await handle({ type: "explain", requestId: "req_1" }, d)) as ExplainReply;
    expect(r.explanation?.spans[0].text).toBe("bad");
    expect(calls).toEqual(["GET https://api.example.org/v1/requests/req_1/explanation", "GET https://api.example.org/v1/requests/req_1/explanation"]);
    expect(d.sleep).toHaveBeenCalledWith(700);
  });
});

describe("shared queue", () => {
  const items = (n: number) => Array.from({ length: n }, (_, i) => ({ id: `c${i}`, text: `t${i}` }));

  it("keeps two requests in flight over all batches together", async () => {
    let running = 0;
    let peak = 0;
    const { d } = deps(() => json({}));
    d.fetch = (async (_u: string, init?: RequestInit) => {
      running++;
      peak = Math.max(peak, running);
      await new Promise((r) => setTimeout(r, 1));
      running--;
      return json(textResult(`req_${bodyText(init)}`, "allow"));
    }) as unknown as typeof fetch;
    await Promise.all([1, 2, 3].map(() => handle({ type: "moderate", items: items(4) }, d)));
    expect(peak).toBe(2);
  });

  it("answers a message with the verdicts of its own items without waiting for others", async () => {
    const { d } = deps((_u, init) => json(textResult(`req_${bodyText(init)}`, "remove")));
    const r = (await handle({ type: "moderate", items: [{ id: "only", text: "x" }] }, d)) as ModerateReply;
    expect(Object.keys(r.verdicts)).toEqual(["only"]);
  });

  it("asks for a later retry of items that ended in a 429, and keeps the others", async () => {
    const { d, calls } = deps((_u, init) =>
      bodyText(init) === "t1"
        ? json({ type: "x/rate_limited", detail: "" }, 429, { "retry-after": "2" })
        : json(textResult("req_ok", "allow")),
    );
    const r = (await handle({ type: "moderate", items: items(3) }, d)) as ModerateReply;
    expect(Object.keys(r.verdicts).sort()).toEqual(["c0", "c2"]);
    expect(r.retry).toEqual(["c1"]);
    expect(r.error).toContain("429");
    expect(calls.filter((c) => c.includes("moderate/text")).length).toBe(2 + 3); // c1 tried 3 times
  });

  it("does not ask for a retry after other failures", async () => {
    const { d } = deps(() => json({ type: "x/internal_error", detail: "" }, 500));
    const r = (await handle({ type: "moderate", items: items(1) }, d)) as ModerateReply;
    expect(r.retry).toBeUndefined();
  });

  it("stops after a 401: later items are not sent and the reply has no retry list", async () => {
    const { d, calls } = deps(() => json({ type: "x/unauthorized", detail: "bad key" }, 401));
    const r1 = (await handle({ type: "moderate", items: items(1) }, d)) as ModerateReply;
    const r2 = (await handle({ type: "moderate", items: items(3) }, d)) as ModerateReply;
    expect(r1.error).toContain("401");
    expect(r2.error).toContain("401");
    expect(r2.retry).toBeUndefined();
    expect(calls).toHaveLength(1);
  });

  it("threads go through the same queue and a 429 there asks for a retry of every message", async () => {
    const thread = {
      type: "moderate_thread" as const,
      messages: [
        { id: "m1", author_id: "a1", text: "x", reply_to: null },
        { id: "m2", author_id: "a2", text: "y", reply_to: "m1" },
      ],
    };
    const { d } = deps(() => json({ type: "x/rate_limited", detail: "" }, 429, { "retry-after": "1" }));
    const r = (await handle(thread, d)) as ModerateReply;
    expect(r.retry).toEqual(["m1", "m2"]);
  });
});

describe("thread fallback and message trust", () => {
  const thread = {
    type: "moderate_thread" as const,
    messages: [
      { id: "m1", author_id: "a1", text: "x", reply_to: null },
      { id: "m2", author_id: "a2", text: "y", reply_to: "m1" },
    ],
  };

  it("does not fall back on rate_limiter_unavailable", async () => {
    const { d, calls } = deps(() => json({ type: "x/rate_limiter_unavailable", detail: "" }, 503));
    const r = (await handle(thread, d)) as ModerateReply;
    expect(r.error).toContain("503");
    expect(calls).toEqual(["POST https://api.example.org/v1/moderate/thread"]);
  });

  it("uses single calls for a one-message thread", async () => {
    const { d, calls } = deps(() => json(textResult("req_1", "allow")));
    await handle({ type: "moderate_thread", messages: [thread.messages[0]] }, d);
    expect(calls).toEqual(["POST https://api.example.org/v1/moderate/text"]);
  });

  it("accepts only our own content script or pages", () => {
    const origin = "chrome-extension://abc/";
    expect(isTrustedSender({ id: "abc", tab: { id: 1 }, url: "https://www.youtube.com/watch" }, "abc", origin)).toBe(true);
    expect(isTrustedSender({ id: "abc", url: "chrome-extension://abc/options.html" }, "abc", origin)).toBe(true);
    expect(isTrustedSender({ id: "other", tab: { id: 1 } }, "abc", origin)).toBe(false);
    expect(isTrustedSender({ tab: { id: 1 } }, "abc", origin)).toBe(false);
    expect(isTrustedSender({ id: "abc", url: "https://evil.example/" }, "abc", origin)).toBe(false);
  });

  it("rejects malformed messages", () => {
    expect(isMsg({ type: "explain", requestId: "req_1" })).toBe(true);
    expect(isMsg({ type: "moderate", items: [{ id: "a", text: "t" }] })).toBe(true);
    expect(isMsg({ type: "moderate", items: [{ id: "a" }] })).toBe(false);
    expect(isMsg({ type: "explain" })).toBe(false);
    expect(isMsg({ type: "nope" })).toBe(false);
    expect(isMsg(null)).toBe(false);
  });
});

describe("ready", () => {
  it("is true only when the settings are valid", async () => {
    expect(await handle({ type: "ready" }, deps(() => json({})).d)).toEqual({ ready: true });
    expect(await handle({ type: "ready" }, deps(() => json({}), { ...S, apiKey: "" }).d)).toEqual({ ready: false });
    expect(isMsg({ type: "ready" })).toBe(true);
  });
});
