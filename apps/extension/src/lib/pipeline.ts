import { applyVerdict, isLive } from "./overlay";
import type { ExplainReply, ModerateReply, Msg } from "./types";
import { planRequests, toThreadMessages, type CommentRef } from "./youtube";

export type Send = (msg: Msg) => Promise<ModerateReply | undefined>;

/** Rejects when `p` has not settled after `ms`: a service worker that was shut down may never answer. */
export function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const t = setTimeout(() => reject(new Error("The extension's service worker gave no answer.")), ms);
    p.then(
      (v) => (clearTimeout(t), resolve(v)),
      (e) => (clearTimeout(t), reject(e)),
    );
  });
}

function show(
  refs: CommentRef[],
  reply: ModerateReply | undefined,
  explain: (id: string) => Promise<ExplainReply>,
  warn: (m: string) => void,
  retry: (c: CommentRef) => void,
): void {
  // No reply, or an error reply, leaves the comments exactly as they are (visible, unblurred).
  if (!reply || typeof reply !== "object") return;
  if (reply.error) warn(reply.error);
  const again = new Set(reply.retry ?? []);
  for (const c of refs) {
    const v = reply.verdicts?.[c.id];
    if (v) applyVerdict(c, v, explain);
    else if (again.has(c.id)) retry(c);
  }
}

/** Send one batch to the service worker; every failure is contained and never touches the page. */
export async function processBatch(
  batch: CommentRef[],
  topOf: (threadId: string) => CommentRef | undefined,
  send: Send,
  explain: (id: string) => Promise<ExplainReply>,
  warn: (m: string) => void,
  retry: (c: CommentRef) => void = () => {},
): Promise<void> {
  // Drop refs whose element was reused or removed while they waited in the queue.
  const plan = planRequests(batch.filter(isLive), (t) => {
    const top = topOf(t);
    return top && isLive(top) ? top : undefined;
  });
  const run = async (refs: CommentRef[], build: () => Promise<Msg>) => {
    try {
      show(refs, await send(await build()), explain, warn, retry);
    } catch (e) {
      // The reply was lost (worker shut down, extension reloaded): the comments stay visible
      // and are tried again later.
      warn(e instanceof Error ? e.message : String(e));
      for (const c of refs) retry(c);
    }
  };
  // One message per comment: the worker's shared queue limits the requests in flight, and each
  // verdict is shown as soon as its own reply arrives instead of waiting for the slowest comment.
  await Promise.all(
    plan.singles.map((c) => run([c], async () => ({ type: "moderate", items: [{ id: c.id, text: c.text }] }))),
  );
  for (const group of plan.threads) {
    await run(group, async () => ({ type: "moderate_thread", messages: await toThreadMessages(group) }));
  }
}
