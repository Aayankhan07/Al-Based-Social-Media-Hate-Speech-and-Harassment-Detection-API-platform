import { describe, expect, it, vi } from "vitest";
import { RetryLater } from "./retry-later";

describe("RetryLater", () => {
  it("re-adds an item after a delay, a bounded number of times", () => {
    vi.useFakeTimers();
    const add = vi.fn();
    const r = new RetryLater<{ id: string }>(add, { max: 2, delayMs: 1000 });
    const item = { id: "c1" };
    expect(r.schedule(item)).toBe(true);
    expect(add).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1000);
    expect(add).toHaveBeenCalledTimes(1);
    expect(r.schedule(item)).toBe(true);
    vi.advanceTimersByTime(2000); // the second wait is longer
    expect(add).toHaveBeenCalledTimes(2);
    expect(r.schedule(item)).toBe(false); // bounded
    vi.advanceTimersByTime(100000);
    expect(add).toHaveBeenCalledTimes(2);
    expect(r.schedule({ id: "c2" })).toBe(true); // other comments have their own count
    vi.useRealTimers();
  });
});
