import { expect, it } from "vitest";
import { mergeSpans } from "./spans";

it("splits text by spans with weights", () => {
  const segs = mergeSpans("you are bad people", [{ start: 8, end: 11, text: "bad", weight: 1 }]);
  expect(segs).toEqual([
    { text: "you are ", weight: null },
    { text: "bad", weight: 1 },
    { text: " people", weight: null },
  ]);
});

it("handles overlapping spans by max weight", () => {
  const segs = mergeSpans("abcd", [
    { start: 0, end: 3, text: "abc", weight: 0.4 },
    { start: 1, end: 4, text: "bcd", weight: 0.9 },
  ]);
  expect(segs.map((s) => s.weight)).toEqual([0.4, 0.9]);
  expect(segs.map((s) => s.text)).toEqual(["a", "bcd"]);
});

it("returns one plain segment with no spans", () => {
  expect(mergeSpans("hello", [])).toEqual([{ text: "hello", weight: null }]);
});
