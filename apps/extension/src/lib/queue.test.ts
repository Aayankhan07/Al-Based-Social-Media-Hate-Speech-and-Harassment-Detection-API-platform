import { describe, expect, it } from "vitest";
import { ApiError } from "./api";
import { RequestQueue } from "./queue";

/** A fake clock: sleeping advances time, and every sleep is recorded. */
function clock() {
  const c = { t: 0, slept: [] as number[] };
  return {
    c,
    d: {
      now: () => c.t,
      sleep: async (ms: number) => {
        c.slept.push(ms);
        c.t += ms;
      },
    },
  };
}

const tick = () => new Promise((r) => setTimeout(r, 0));

describe("RequestQueue", () => {
  it("runs at most two requests at once over all callers", async () => {
    const { d } = clock();
    const q = new RequestQueue(d);
    let running = 0;
    let peak = 0;
    const job = async () => {
      running++;
      peak = Math.max(peak, running);
      await tick();
      running--;
      return 1;
    };
    // Three "batches" of four, all submitted together.
    await Promise.all(Array.from({ length: 12 }, () => q.run(job)));
    expect(peak).toBe(2);
  });

  it("pauses the whole queue for Retry-After after a 429 and then retries the job", async () => {
    const { c, d } = clock();
    const q = new RequestQueue(d);
    const startedAt: Record<string, number> = {};
    let first = true;
    const limited = () => {
      if (first) {
        first = false;
        return Promise.reject(new ApiError(429, "rate_limited", 5, ""));
      }
      return Promise.resolve("a");
    };
    const other = async () => {
      startedAt.other = c.t;
      return "b";
    };
    const a = q.run(limited);
    await tick(); // the first job has been refused and the queue is paused
    const b = q.run(other); // submitted while paused
    expect(await Promise.all([a, b])).toEqual(["a", "b"]);
    expect(c.slept).toContain(5000);
    expect(startedAt.other).toBeGreaterThanOrEqual(5000); // did not start before the pause ended
  });

  it("caps the pause at 30 s and uses 1 s without Retry-After", async () => {
    const { c, d } = clock();
    const q = new RequestQueue(d);
    let n = 0;
    await q.run(async () => {
      if (n++ === 0) throw new ApiError(429, "rate_limited", 3600, "");
      return 1;
    });
    let m = 0;
    await q.run(async () => {
      if (m++ === 0) throw new ApiError(429, "rate_limited", null, "");
      return 1;
    });
    expect(c.slept).toEqual([30000, 1000]);
  });

  it("gives up after 3 attempts with the 429 and does not retry other errors", async () => {
    const { c, d } = clock();
    const q = new RequestQueue(d);
    let tries = 0;
    await expect(
      q.run(async () => {
        tries++;
        throw new ApiError(429, "rate_limited", 1, "");
      }),
    ).rejects.toMatchObject({ status: 429 });
    expect(tries).toBe(3);
    expect(c.slept).toEqual([1000, 1000]);
    let other = 0;
    await expect(
      q.run(async () => {
        other++;
        throw new ApiError(500, "internal_error", null, "");
      }),
    ).rejects.toMatchObject({ status: 500 });
    expect(other).toBe(1);
  });

  it("stops calling the API after a 401 or 403 until the credentials change", async () => {
    const { d } = clock();
    const q = new RequestQueue(d);
    let calls = 0;
    const bad = async () => {
      calls++;
      throw new ApiError(401, "unauthorized", null, "");
    };
    await expect(q.run(bad, "k1")).rejects.toMatchObject({ status: 401 });
    await expect(q.run(bad, "k1")).rejects.toMatchObject({ status: 401 });
    await expect(q.run(bad, "k1")).rejects.toMatchObject({ status: 401 });
    expect(calls).toBe(1);
    await expect(q.run(bad, "k2")).rejects.toMatchObject({ status: 401 }); // new key: tried again
    expect(calls).toBe(2);
    const ok = new RequestQueue(d);
    await expect(
      ok.run(async () => {
        throw new ApiError(403, "forbidden", null, "");
      }, "k"),
    ).rejects.toMatchObject({ status: 403 });
    await expect(ok.run(async () => 1, "k")).rejects.toMatchObject({ status: 403 });
    await expect(ok.run(async () => 1, "k2")).resolves.toBe(1);
  });

  it("jobs waiting when a 401 arrives are refused without a call", async () => {
    const { d } = clock();
    const q = new RequestQueue(d);
    let calls = 0;
    const bad = async () => {
      calls++;
      await tick();
      throw new ApiError(401, "unauthorized", null, "");
    };
    const results = await Promise.allSettled(Array.from({ length: 6 }, () => q.run(bad, "k")));
    expect(results.every((r) => r.status === "rejected")).toBe(true);
    expect(calls).toBe(2); // the two that were already in flight
  });
});
