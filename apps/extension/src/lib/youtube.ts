import { clearVerdict, commentText, isLive } from "./overlay";
import type { ThreadMessageIn } from "./types";

// Every assumption about YouTube's page structure lives here (checked in the live demo).
export const SELECTORS = {
  thread: "ytd-comment-thread-renderer",
  comment: "ytd-comment-view-model, ytd-comment-renderer",
  text: "#content-text",
  author: "#author-text",
  replies: "ytd-comment-replies-renderer",
};
export { isLive };

export type CommentRef = { id: string; textEl: HTMLElement; text: string; author: string; threadId: string; isReply: boolean };

let counter = 0;

/** Comments not seen before; marks their text element so each is returned once. */
export function collectNew(root: ParentNode): CommentRef[] {
  const out: CommentRef[] = [];
  for (const el of Array.from(root.querySelectorAll(SELECTORS.comment))) {
    const textEl = el.querySelector<HTMLElement>(SELECTORS.text);
    if (!textEl) continue;
    const text = commentText(textEl);
    if (textEl.dataset.modId !== undefined) {
      if (textEl.dataset.modText === text) continue;
      // YouTube reused this element for another comment: the old verdict no longer applies.
      clearVerdict(textEl);
      delete textEl.dataset.modId;
    }
    textEl.dataset.modText = text;
    const thread = el.closest<HTMLElement>(SELECTORS.thread);
    if (!text || !thread) {
      delete textEl.dataset.modId;
      continue;
    }
    const isReply = el.closest(SELECTORS.replies) !== null;
    // A new top comment means YouTube reused the thread renderer: start a new thread id.
    if (!thread.dataset.modThread || !isReply) thread.dataset.modThread = `t${++counter}`;
    const id = `c${++counter}`;
    textEl.dataset.modId = id;
    out.push({
      id,
      textEl,
      text,
      author: el.querySelector(SELECTORS.author)?.textContent?.trim() ?? "",
      threadId: thread.dataset.modThread!,
      isReply,
    });
  }
  return out;
}

/** Reply chains with >= minReplies new replies go to /v1/moderate/thread (spec 10). */
export function planRequests(
  batch: CommentRef[],
  topOf: (threadId: string) => CommentRef | undefined,
  minReplies = 3,
): { singles: CommentRef[]; threads: CommentRef[][] } {
  const replies = new Map<string, CommentRef[]>();
  for (const c of batch) if (c.isReply) replies.set(c.threadId, [...(replies.get(c.threadId) ?? []), c]);
  const chains = [...replies].filter(([, rs]) => rs.length >= minReplies).map(([t]) => t);
  const threads = chains.map((t) => {
    const top = topOf(t);
    return top ? [top, ...replies.get(t)!] : replies.get(t)!;
  });
  return { singles: batch.filter((c) => !chains.includes(c.threadId)), threads };
}

/** Opaque author id: first 16 hex characters of SHA-256 of the visible handle. */
export async function authorId(name: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(name));
  return Array.from(new Uint8Array(digest).slice(0, 8), (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function toThreadMessages(group: CommentRef[]): Promise<ThreadMessageIn[]> {
  const top = group[0].isReply ? null : group[0];
  return Promise.all(
    group.map(async (c) => ({
      id: c.id,
      author_id: await authorId(c.author || "unknown"),
      text: c.text,
      reply_to: top === null || c === top ? null : top.id,
    })),
  );
}
