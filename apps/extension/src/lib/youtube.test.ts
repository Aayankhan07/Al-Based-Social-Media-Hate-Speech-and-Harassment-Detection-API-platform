// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import { collectNew, isLive, planRequests, type CommentRef } from "./youtube";

const COMMENT = (author: string, text: string) =>
  `<ytd-comment-view-model><a id="author-text">${author}</a><span id="content-text">${text}</span></ytd-comment-view-model>`;

beforeEach(() => {
  document.body.innerHTML = `
    <ytd-comment-thread-renderer>
      ${COMMENT("@alice", "first comment")}
      <ytd-comment-replies-renderer>${COMMENT("@bob", "reply one")}${COMMENT("@carol", "  ")}</ytd-comment-replies-renderer>
    </ytd-comment-thread-renderer>`;
});

describe("collectNew", () => {
  it("finds comments once, skips empty ones and marks replies", () => {
    const refs = collectNew(document);
    expect(refs.map((r) => [r.text, r.author, r.isReply])).toEqual([
      ["first comment", "@alice", false],
      ["reply one", "@bob", true],
    ]);
    expect(refs[0].threadId).toBe(refs[1].threadId);
    expect(collectNew(document)).toEqual([]);
  });
});

function ref(id: string, threadId: string, isReply: boolean): CommentRef {
  return { id, textEl: document.createElement("span"), text: id, author: `@${id}`, threadId, isReply };
}

describe("planRequests", () => {
  it("sends a top comment with 3+ new replies as one thread, the rest singly", () => {
    const top1 = ref("t1", "T1", false);
    const batch = [top1, ref("r1", "T1", true), ref("r2", "T1", true), ref("r3", "T1", true), ref("r4", "T2", true), ref("t3", "T3", false)];
    const tops = new Map([["T1", top1]]);
    const plan = planRequests(batch, (t) => tops.get(t));
    expect(plan.threads.map((g) => g.map((c) => c.id))).toEqual([["t1", "r1", "r2", "r3"]]);
    expect(plan.singles.map((c) => c.id)).toEqual(["r4", "t3"]);
  });
});

describe("collectNew with reused elements", () => {
  it("re-collects a text element whose comment changed and drops the old verdict", () => {
    const [first] = collectNew(document);
    first.textEl.classList.add("mod-blur");
    first.textEl.insertAdjacentHTML("afterend", '<div class="mod-bar"></div>');
    first.textEl.textContent = "a different comment";
    const again = collectNew(document);
    expect(again.map((r) => r.text)).toEqual(["a different comment"]);
    expect(again[0].id).not.toBe(first.id);
    expect(first.textEl.classList.contains("mod-blur")).toBe(false);
    expect(document.querySelector(".mod-bar")).toBeNull();
  });

  it("clears the old verdict when the reused element becomes empty", () => {
    const [first] = collectNew(document);
    first.textEl.classList.add("mod-blur");
    first.textEl.textContent = "";
    expect(collectNew(document)).toEqual([]);
    expect(first.textEl.classList.contains("mod-blur")).toBe(false);
  });
});

describe("reused thread renderer", () => {
  it("gives a new top comment a new thread id and does not reuse the old top", () => {
    const [top, reply] = collectNew(document);
    const topEl = document.querySelector<HTMLElement>("ytd-comment-thread-renderer > ytd-comment-view-model #content-text")!;
    topEl.textContent = "another video's top comment";
    const replyEl = reply.textEl;
    replyEl.textContent = "another reply";
    const again = collectNew(document);
    expect(again.map((r) => r.isReply)).toEqual([false, true]);
    expect(again[0].threadId).toBe(again[1].threadId);
    expect(again[0].threadId).not.toBe(top.threadId);
  });

  it("isLive is false once the element is reused or removed", () => {
    const [top] = collectNew(document);
    expect(isLive(top)).toBe(true);
    top.textEl.textContent = "changed";
    expect(isLive(top)).toBe(false);
  });
});
