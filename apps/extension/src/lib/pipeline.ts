import { applyVerdict, isLive } from "./overlay";
import type { ExplainReply, ModerateReply, Msg } from "./types";
import { planRequests, toThreadMessages, type CommentRef } from "./youtube";

export type Send = (msg: Msg) => Promise<ModerateReply | undefined>;

function show(refs: CommentRef[], reply: ModerateReply | undefined, explain: (id: string) => Promise<ExplainReply>, warn: (m: string) => void): void {
  // No reply, or an error reply, leaves the comments exactly as they are (visible, unblurred).
  if (!reply || typeof reply !== "object") return;
  if (reply.error) warn(reply.error);
  for (const c of refs) {
    const v = reply.verdicts?.[c.id];
    if (v) applyVerdict(c, v, explain);
  }
}

/** Send one batch to the service worker; every failure is contained and never touches the page. */
export async function processBatch(
  batch: CommentRef[],
  topOf: (threadId: string) => CommentRef | undefined,
  send: Send,
  explain: (id: string) => Promise<ExplainReply>,
  warn: (m: string) => void,
): Promise<void> {
  // Drop refs whose element was reused or removed while they waited in the queue.
  const plan = planRequests(batch.filter(isLive), (t) => {
    const top = topOf(t);
    return top && isLive(top) ? top : undefined;
  });
  const run = async (refs: CommentRef[], build: () => Promise<Msg>) => {
    try {
      show(refs, await send(await build()), explain, warn);
    } catch (e) {
      warn(e instanceof Error ? e.message : String(e));
    }
  };
  if (plan.singles.length) {
    await run(plan.singles, async () => ({ type: "moderate", items: plan.singles.map((c) => ({ id: c.id, text: c.text })) }));
  }
  for (const group of plan.threads) {
    await run(group, async () => ({ type: "moderate_thread", messages: await toThreadMessages(group) }));
  }
}
