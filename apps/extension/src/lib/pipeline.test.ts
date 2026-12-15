// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import { processBatch, type Send } from "./pipeline";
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
