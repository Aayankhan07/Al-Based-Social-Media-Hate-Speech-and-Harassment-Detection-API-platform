import { describe, expect, it } from "vitest";
import { cpToUtf16, segments } from "./offsets";

describe("offsets", () => {
  it("converts code point offsets to UTF-16 indices", () => {
    expect(cpToUtf16("abc", 2)).toBe(2);
    expect(cpToUtf16("😀 bad", 2)).toBe(3);
    expect(cpToUtf16("x", 9)).toBe(1);
  });

  it("splits text into weighted segments", () => {
    expect(segments("😀 bad day", [{ start: 2, end: 5, text: "bad", weight: 0.8 }])).toEqual([
      { text: "😀 ", weight: null },
      { text: "bad", weight: 0.8 },
      { text: " day", weight: null },
    ]);
  });

  it("keeps the larger weight where spans overlap", () => {
    expect(
      segments("abcd", [
        { start: 0, end: 3, text: "abc", weight: 0.2 },
        { start: 1, end: 2, text: "b", weight: 0.9 },
      ]),
    ).toEqual([
      { text: "a", weight: 0.2 },
      { text: "b", weight: 0.9 },
      { text: "c", weight: 0.2 },
      { text: "d", weight: null },
    ]);
  });
});
