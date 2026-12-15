import { Batcher } from "./lib/batcher";
import { processBatch } from "./lib/pipeline";
import type { ExplainReply, Msg, ReadyReply } from "./lib/types";
import { collectNew, isLive, type CommentRef } from "./lib/youtube";

function send<T>(msg: Msg): Promise<T> {
  return chrome.runtime.sendMessage(msg) as Promise<T>;
}

const explain = (requestId: string) => send<ExplainReply>({ type: "explain", requestId });
const tops = new Map<string, CommentRef>();
let warned = false;
const warn = (m: string) => {
  if (warned) return;
  warned = true;
  console.warn(`[moderation demo] ${m}`);
};

const batcher = new Batcher<CommentRef>(
  (batch) => processBatch(batch, (t) => tops.get(t), (m) => send(m), explain, warn),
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
