import { ApiError } from "./api";

export type QueueDeps = { sleep: (ms: number) => Promise<void>; now: () => number };

const MAX_WAIT_S = 30;

/**
 * One queue for every request the service worker makes (all batches, all tabs): at most two in
 * flight, the whole queue pauses while the API says to wait, and it stops for good on 401/403.
 *
 * DECISION: state lives in the worker's memory. If Chrome shuts the worker down, in-flight jobs
 * are lost; the content script sees its message fail and retries later (pipeline.ts).
 */
export class RequestQueue {
  private waiting: Array<() => void> = [];
  private running = 0;
  private pausedUntil = 0;
  private halted: { key: string; error: ApiError } | null = null;

  constructor(
    private readonly d: QueueDeps,
    private readonly concurrency = 2,
    private readonly maxAttempts = 3,
  ) {}

  /**
   * Run `fn` when a slot is free. A 429 pauses the whole queue for Retry-After (at most 30 s,
   * 1 s when absent) and the job tries again, up to maxAttempts, then fails with the 429.
   * A 401/403 refuses this and every later job for the same `key` (the credentials) without
   * calling the API; a different key tries again.
   */
  async run<T>(fn: () => Promise<T>, key = ""): Promise<T> {
    await this.slot();
    try {
      for (let attempt = 1; ; attempt++) {
        if (this.halted && this.halted.key === key) throw this.halted.error;
        for (let wait = this.pausedUntil - this.d.now(); wait > 0; wait = this.pausedUntil - this.d.now()) {
          await this.d.sleep(wait);
        }
        try {
          return await fn();
        } catch (e) {
          if (e instanceof ApiError && (e.status === 401 || e.status === 403)) this.halted = { key, error: e };
          if (!(e instanceof ApiError) || e.status !== 429 || attempt >= this.maxAttempts) throw e;
          const until = this.d.now() + Math.min(e.retryAfterS ?? 1, MAX_WAIT_S) * 1000;
          this.pausedUntil = Math.max(this.pausedUntil, until);
        }
      }
    } finally {
      this.running--;
      this.waiting.shift()?.();
    }
  }

  private slot(): Promise<void> {
    if (this.running < this.concurrency) {
      this.running++;
      return Promise.resolve();
    }
    // The slot is handed over by finally{} above, which leaves `running` unchanged.
    return new Promise((resolve) => this.waiting.push(() => { this.running++; resolve(); }));
  }
}
