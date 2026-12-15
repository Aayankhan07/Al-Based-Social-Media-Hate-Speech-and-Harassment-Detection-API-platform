import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Batcher } from "./batcher";

describe("Batcher", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("flushes 500 ms after the last item", () => {
    const out: string[][] = [];
    const b = new Batcher<string>((items) => void out.push(items));
    b.add("a");
    vi.advanceTimersByTime(400);
    b.add("b");
    vi.advanceTimersByTime(400);
    expect(out).toEqual([]);
    vi.advanceTimersByTime(100);
    expect(out).toEqual([["a", "b"]]);
  });

  it("flushes at once at 20 items", () => {
    const out: number[][] = [];
    const b = new Batcher<number>((items) => void out.push(items));
    for (let i = 0; i < 21; i++) b.add(i);
    expect(out).toHaveLength(1);
    expect(out[0]).toHaveLength(20);
    vi.advanceTimersByTime(500);
    expect(out[1]).toEqual([20]);
  });
});
