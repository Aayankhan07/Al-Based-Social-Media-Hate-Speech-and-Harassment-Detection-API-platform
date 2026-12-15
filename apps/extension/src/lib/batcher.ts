/** Collects items and flushes them 500 ms after the last one, or at once at 20 (spec 10). */
export class Batcher<T> {
  private queue: T[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    private readonly flush: (items: T[]) => void | Promise<void>,
    private readonly max = 20,
    private readonly waitMs = 500,
    private readonly onError: (e: unknown) => void = () => {},
  ) {}

  add(item: T): void {
    this.queue.push(item);
    if (this.queue.length >= this.max) {
      this.flushNow();
      return;
    }
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = setTimeout(() => this.flushNow(), this.waitMs);
  }

  flushNow(): void {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    if (!this.queue.length) return;
    const items = this.queue;
    this.queue = [];
    // A failed flush must not become an unhandled rejection or stop later flushes.
    try {
      Promise.resolve(this.flush(items)).catch(this.onError);
    } catch (e) {
      this.onError(e);
    }
  }
}
