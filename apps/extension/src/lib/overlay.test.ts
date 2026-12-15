// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import { applyVerdict, renderSpans } from "./overlay";
import type { ExplainReply, Verdict } from "./types";
import type { CommentRef } from "./youtube";

function comment(text: string): CommentRef {
  document.body.innerHTML = `<div><span id="content-text"></span></div>`;
  const textEl = document.getElementById("content-text")!;
  textEl.textContent = text;
  return { id: "c1", textEl, text, author: "@a", threadId: "T1", isReply: false };
}

const V: Verdict = { blur: true, label: "hate", severity: "high", action: "remove", requestId: "req_1", spans: [], explainable: true };
const buttonNamed = (name: string) =>
  Array.from(document.querySelectorAll<HTMLButtonElement>(".mod-bar button")).find((b) => b.textContent === name)!;

describe("applyVerdict", () => {
  it("does nothing when the verdict does not blur", () => {
    const c = comment("hello");
    applyVerdict(c, { ...V, blur: false }, vi.fn());
    expect(c.textEl.classList.contains("mod-blur")).toBe(false);
    expect(document.querySelector(".mod-bar")).toBeNull();
  });

  it("blurs, labels and can be shown anyway", () => {
    const c = comment("you are bad");
    applyVerdict(c, V, vi.fn());
    expect(c.textEl.classList.contains("mod-blur")).toBe(true);
    expect(document.querySelector(".mod-bar")!.textContent).toContain("hate · high");
    buttonNamed("Show anyway").click();
    expect(c.textEl.classList.contains("mod-blur")).toBe(false);
  });

  it("Why? fetches pending spans and highlights them", async () => {
    const c = comment("you are bad");
    const explain = vi.fn(
      async (_id: string): Promise<ExplainReply> => ({ explanation: { method: "occlusion", spans: [{ start: 8, end: 11, text: "bad", weight: 0.7 }] } }),
    );
    applyVerdict(c, V, explain);
    buttonNamed("Why?").click();
    await vi.waitFor(() => expect(document.querySelector(".mod-why mark")?.textContent).toBe("bad"));
    expect(explain).toHaveBeenCalledWith("req_1");
  });
});

describe("renderSpans", () => {
  it("never interprets comment text as HTML", () => {
    const panel = document.createElement("div");
    renderSpans(panel, "<img src=x onerror=alert(1)> bad", [{ start: 29, end: 32, text: "bad", weight: 0.5 }]);
    expect(panel.querySelector("img")).toBeNull();
    expect(panel.textContent).toContain("<img src=x onerror=alert(1)>");
    expect(panel.querySelector("mark")?.textContent).toBe("bad");
  });

  it("says so when there are no spans", () => {
    const panel = document.createElement("div");
    renderSpans(panel, "x", []);
    expect(panel.textContent).toBe("No word-level explanation for this comment.");
  });
});

describe("stale verdicts", () => {
  it("ignores a verdict for text the element no longer shows", () => {
    const c = comment("old text");
    c.textEl.textContent = "new text";
    applyVerdict(c, V, vi.fn());
    expect(c.textEl.classList.contains("mod-blur")).toBe(false);
    expect(document.querySelector(".mod-bar")).toBeNull();
  });

  it("does not stack bars when applied twice", () => {
    const c = comment("you are bad");
    applyVerdict(c, V, vi.fn());
    applyVerdict(c, V, vi.fn());
    expect(document.querySelectorAll(".mod-bar")).toHaveLength(1);
  });

  it("shows an error from Why? when explain rejects", async () => {
    const c = comment("you are bad");
    applyVerdict(c, V, vi.fn(async () => Promise.reject(new Error("gone"))));
    buttonNamed("Why?").click();
    await vi.waitFor(() => expect(document.querySelector(".mod-why")!.textContent).toContain("No explanation"));
  });
});

describe("fix round 1", () => {
  it("Why? can be retried after a failure and reuses its panel", async () => {
    const c = comment("you are bad");
    const explain = vi
      .fn<(id: string) => Promise<ExplainReply>>()
      .mockResolvedValueOnce({ explanation: null, error: "still computing" })
      .mockResolvedValueOnce({ explanation: { method: "occlusion", spans: [{ start: 8, end: 11, text: "bad", weight: 0.7 }] } });
    applyVerdict(c, V, explain);
    const why = buttonNamed("Why?");
    why.click();
    await vi.waitFor(() => expect(document.querySelector(".mod-why")!.textContent).toBe("still computing"));
    expect(why.disabled).toBe(false);
    why.click();
    await vi.waitFor(() => expect(document.querySelector(".mod-why mark")?.textContent).toBe("bad"));
    expect(document.querySelectorAll(".mod-why")).toHaveLength(1);
  });

  it("does not blur again a comment the user revealed", () => {
    const c = comment("you are bad");
    applyVerdict(c, V, vi.fn());
    buttonNamed("Show anyway").click();
    applyVerdict(c, V, vi.fn());
    expect(c.textEl.classList.contains("mod-blur")).toBe(false);
  });

  it("blurs comments longer than the request limit", () => {
    const long = "x".repeat(12000);
    const c = comment(long);
    c.text = long.slice(0, 10000);
    applyVerdict(c, V, vi.fn());
    expect(c.textEl.classList.contains("mod-blur")).toBe(true);
  });
});
