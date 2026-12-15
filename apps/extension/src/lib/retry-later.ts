export type RetryOptions = { max: number; delayMs: number };

/**
 * Puts an item back into the queue after a delay, a bounded number of times per item
 * (each wait is longer than the one before). Used for comments whose request ended in a 429
 * or whose reply was lost (the service worker was shut down).
 */
export class RetryLater<T extends { id: string }> {
  private tries = new Map<string, number>();

  constructor(
    private readonly add: (item: T) => void,
    private readonly opts: RetryOptions = { max: 3, delayMs: 20_000 },
  ) {}

  /** False when the item has used up its retries. */
  schedule(item: T): boolean {
    const n = (this.tries.get(item.id) ?? 0) + 1;
    if (n > this.opts.max) return false;
    this.tries.set(item.id, n);
    setTimeout(() => this.add(item), this.opts.delayMs * n);
    return true;
  }
}
