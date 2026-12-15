import { Batcher } from "./lib/batcher";
import { processBatch, withTimeout } from "./lib/pipeline";
import { RetryLater } from "./lib/retry-later";
import type { ExplainReply, Msg, ReadyReply } from "./lib/types";
import { collectNew, isLive, type CommentRef } from "./lib/youtube";

// A reply can wait behind a 429 pause of up to 30 s per attempt; a worker that was shut down
// may never answer at all.
const REPLY_TIMEOUT_MS = 150_000;

function send<T>(msg: Msg): Promise<T> {
  return withTimeout(chrome.runtime.sendMessage(msg) as Promise<T>, REPLY_TIMEOUT_MS);
}

const explain = (requestId: string) => send<ExplainReply>({ type: "explain", requestId });
const tops = new Map<string, CommentRef>();
let warned = false;
const warn = (m: string) => {
  if (warned) return;
  warned = true;
  console.warn(`[moderation demo] ${m}`);
};

// Comments whose request was rate limited or whose reply was lost are queued again later (bounded).
const retrier = new RetryLater<CommentRef>((c) => batcher.add(c));

const batcher: Batcher<CommentRef> = new Batcher<CommentRef>(
  (batch) => processBatch(batch, (t) => tops.get(t), (m) => send(m), explain, warn, (c) => void retrier.schedule(c)),
  20,
  500,
  (e) => warn(e instanceof Error ? e.message : String(e)),
);

function scan(): void {
  // DECISION: YouTube navigates without page loads, so the script runs on every page and acts on /watch.
  if (location.pathname !== "/watch") return;
  for (const [t, top] of tops) if (!isLive(top)) tops.delete(t);
  for (const c of collectNew(document)) {
    if (!c.isReply) tops.set(c.threadId, c);
    batcher.add(c);
  }
}

// The key stays in the service worker: the content script only learns whether the extension is
// configured. Unconfigured (or a worker that does not answer): do nothing at all.
send<ReadyReply>({ type: "ready" }).then(
  (r) => {
    if (!r?.ready) return;
    new MutationObserver(scan).observe(document.body, { childList: true, subtree: true });
    scan();
  },
  () => {},
);
