import { afterEach, expect, it, vi } from "vitest";
import {
  circleLayout,
  edgeWidth,
  graphAuthors,
  moderateThread,
  parseThread,
  shorten,
} from "./thread";

afterEach(() => vi.unstubAllGlobals());

it("parses one message per line with optional replies", () => {
  expect(parseThread("u1: hello\n\nu2 > m1: you: there\n u3: @u1 hi ")).toEqual([
    { id: "m1", author_id: "u1", text: "hello", reply_to: null },
    { id: "m2", author_id: "u2", text: "you: there", reply_to: "m1" },
    { id: "m3", author_id: "u3", text: "@u1 hi", reply_to: null },
  ]);
});

it("rejects malformed lines and replies to unknown messages", () => {
  expect(() => parseThread("u1 hello")).toThrow(/Line 1/);
  expect(() => parseThread("u1: a\nu2 > m5: b")).toThrow(/Line 2.*m5/);
});

it("places authors on a circle, first at the top", () => {
  expect(circleLayout(["a", "b", "c", "d"], 200)).toEqual({
    a: { x: 100, y: 24 },
    b: { x: 176, y: 100 },
    c: { x: 100, y: 176 },
    d: { x: 24, y: 100 },
  });
  expect(circleLayout(["a"], 200)).toEqual({ a: { x: 100, y: 100 } });
});

it("scales edge width and shortens arrows", () => {
  expect(edgeWidth(1, 1)).toBe(6);
  expect(edgeWidth(0.5, 1)).toBe(3.5);
  expect(edgeWidth(2, 0)).toBe(1);
  expect(shorten({ x: 0, y: 0 }, { x: 10, y: 0 }, 2)).toEqual({ x: 8, y: 0 });
  expect(shorten({ x: 1, y: 1 }, { x: 1, y: 1 }, 2)).toEqual({ x: 1, y: 1 });
});

it("lists authors in order of appearance, then edge-only authors", () => {
  const msgs = parseThread("u1: a\nu2: b\nu1: c");
  const edges = [{ source: "u2", target: "u9", weight: 1, count: 1, message_ids: ["m2"] }];
  expect(graphAuthors(msgs, edges)).toEqual(["u1", "u2", "u9"]);
});

it("posts the thread as JSON with the key", async () => {
  const f = vi
    .fn<typeof fetch>()
    .mockResolvedValue(new Response(JSON.stringify({ request_id: "req_1" }), { status: 200 }));
  vi.stubGlobal("fetch", f);
  const msgs = parseThread("u1: a\nu2 > m1: b");
  await moderateThread(msgs, "auto", "mk_test_x");
  const [url, init] = f.mock.calls[0];
  expect(String(url)).toMatch(/\/v1\/moderate\/thread$/);
  expect(init?.method).toBe("POST");
  expect(JSON.parse(String(init?.body))).toEqual({ messages: msgs, language: "auto" });
  expect((init?.headers as Record<string, string>).Authorization).toBe("Bearer mk_test_x");
});
