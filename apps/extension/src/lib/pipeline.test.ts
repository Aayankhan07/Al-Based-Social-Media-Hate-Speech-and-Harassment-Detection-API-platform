// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import { processBatch, withTimeout, type Send } from "./pipeline";
import type { ModerateReply, Verdict } from "./types";
import type { CommentRef } from "./youtube";

const V: Verdict = { blur: true, label: "hate", severity: "high", action: "remove", requestId: "r", spans: [], explainable: false };

function comment(id: string, text: string): CommentRef {
  const textEl = document.createElement("span");
  textEl.textContent = text;
  document.body.append(textEl);
  return { id, textEl, text, author: "@a", threadId: "T", isReply: false };
}

describe("processBatch", () => {
  it("blurs the comments the service worker flags", async () => {
    document.body.innerHTML = "";
    const c = comment("c1", "bad");
    const send = vi.fn(async () => ({ verdicts: { c1: V } }) as ModerateReply) as unknown as Send;
    await processBatch([c], () => undefined, send, vi.fn(), () => {});
    expect(c.textEl.classList.contains("mod-blur")).toBe(true);
  });

  it.each([
    ["rejects", () => Promise.reject(new Error("Extension context invalidated."))],
    ["returns nothing", () => Promise.resolve(undefined)],
    ["returns an error", () => Promise.resolve({ verdicts: {}, error: "HTTP 500" })],
  ])("leaves comments visible when the call %s", async (_n, impl) => {
    document.body.innerHTML = "";
    const c = comment("c1", "bad");
    const warn = vi.fn();
    await processBatch([c], () => undefined, vi.fn(impl) as unknown as Send, vi.fn(), warn);
    expect(c.textEl.classList.contains("mod-blur")).toBe(false);
    expect(document.querySelector(".mod-bar")).toBeNull();
  });

  it("keeps going with threads when singles fail", async () => {
    document.body.innerHTML = "";
    const top = comment("t", "top");
    const rs = [1, 2, 3].map((i) => ({ ...comment(`r${i}`, "r"), isReply: true }));
    const send = vi.fn(async (m: { type: string }) => {
      if (m.type === "moderate") throw new Error("x");
      return { verdicts: { t: V } } as ModerateReply;
    });
    await processBatch([top, ...rs, { ...comment("s", "single"), threadId: "S" }].map((c) => c), (t) => (t === "T" ? top : undefined), send as unknown as Send, vi.fn(), () => {});
    expect(send).toHaveBeenCalledTimes(2);
  });
});

describe("processBatch stale refs", () => {
  it("drops refs whose element now belongs to another comment", async () => {
    document.body.innerHTML = "";
    const stale = comment("c1", "old");
    stale.textEl.dataset.modId = "c9";
    const live = comment("c2", "live");
    live.textEl.dataset.modId = "c2";
    const send = vi.fn(async () => ({ verdicts: {} }) as ModerateReply);
    await processBatch([stale, live], () => undefined, send as unknown as Send, vi.fn(), () => {});
    expect(send).toHaveBeenCalledWith({ type: "moderate", items: [{ id: "c2", text: "live" }] });
  });
});

describe("processBatch replies", () => {
  it("sends one message per comment so a slow item does not hold back the others", async () => {
    document.body.innerHTML = "";
    const [a, b, c] = ["a", "b", "c"].map((id) => comment(id, id));
    for (const x of [a, b, c]) x.textEl.dataset.modId = x.id;
    let releaseA: () => void = () => {};
    const send = vi.fn(async (m: { type: string; items: { id: string }[] }) => {
      const id = m.items[0].id;
      if (id === "a") await new Promise<void>((r) => (releaseA = r));
      return { verdicts: { [id]: V } } as ModerateReply;
    });
    const done = processBatch([a, b, c], () => undefined, send as unknown as Send, vi.fn(), () => {});
    await new Promise((r) => setTimeout(r, 5));
    expect(send).toHaveBeenCalledTimes(3);
    expect(send.mock.calls.every(([m]) => m.items.length === 1)).toBe(true);
    // b and c are blurred while a is still waiting.
    expect(b.textEl.classList.contains("mod-blur")).toBe(true);
    expect(c.textEl.classList.contains("mod-blur")).toBe(true);
    expect(a.textEl.classList.contains("mod-blur")).toBe(false);
    releaseA();
    await done;
    expect(a.textEl.classList.contains("mod-blur")).toBe(true);
  });

  it("asks for a later retry of rate-limited comments and leaves them visible", async () => {
    document.body.innerHTML = "";
    const c = comment("c1", "bad");
    c.textEl.dataset.modId = "c1";
    const retry = vi.fn();
    const send = vi.fn(async () => ({ verdicts: {}, error: "429 rate_limited", retry: ["c1"] }) as ModerateReply);
    await processBatch([c], () => undefined, send as unknown as Send, vi.fn(), () => {}, retry);
    expect(retry).toHaveBeenCalledWith(c);
    expect(c.textEl.classList.contains("mod-blur")).toBe(false);
  });

  it("retries later when the reply is lost (the worker was shut down)", async () => {
    document.body.innerHTML = "";
    const c = comment("c1", "bad");
    c.textEl.dataset.modId = "c1";
    const retry = vi.fn();
    const warn = vi.fn();
    const send = vi.fn(async () => {
      throw new Error("The message port closed before a response was received.");
    });
    await processBatch([c], () => undefined, send as unknown as Send, vi.fn(), warn, retry);
    expect(retry).toHaveBeenCalledWith(c);
    expect(c.textEl.classList.contains("mod-blur")).toBe(false);
  });

  it("does not retry after other errors such as a rejected key", async () => {
    document.body.innerHTML = "";
    const c = comment("c1", "bad");
    c.textEl.dataset.modId = "c1";
    const retry = vi.fn();
    const warn = vi.fn();
    const send = vi.fn(async () => ({ verdicts: {}, error: "401 unauthorized" }) as ModerateReply);
    await processBatch([c], () => undefined, send as unknown as Send, vi.fn(), warn, retry);
    expect(retry).not.toHaveBeenCalled();
    expect(warn).toHaveBeenCalledWith("401 unauthorized");
  });
});

describe("withTimeout", () => {
  it("rejects when the worker never answers", async () => {
    vi.useFakeTimers();
    const p = withTimeout(new Promise(() => {}), 1000);
    const assertion = expect(p).rejects.toThrow(/no answer/);
    await vi.advanceTimersByTimeAsync(1000);
    await assertion;
    vi.useRealTimers();
    await expect(withTimeout(Promise.resolve(7), 1000)).resolves.toBe(7);
  });
});
