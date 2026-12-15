import { ApiError, getExplanation, moderateText, moderateThread } from "./api";
import type { RequestQueue } from "./queue";
import { shouldBlur } from "./policy";
import { validateSettings } from "./settings";
import type { Decision, Explanation, ExplainReply, ModerateItem, ModerateReply, Msg, ReadyReply, Settings, Verdict } from "./types";

export type Deps = {
  settings: () => Promise<Partial<Settings>>;
  fetch: typeof fetch;
  sleep: (ms: number) => Promise<void>;
  /** One queue for every API call of the worker (concurrency, 429 pause, stop on 401/403). */
  queue: RequestQueue;
};

export const EXPLAIN_POLL_MS = 700;
export const EXPLAIN_POLLS = 10;
const NOT_CONFIGURED = "Open the extension options and set the API URL and key.";

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function toVerdict(
  r: { request_id: string; language_detected: string; decision: Decision; explanation: Explanation },
  s: Settings,
  fromText: boolean,
): Verdict {
  return {
    blur: shouldBlur(r.decision.recommended_action, r.language_detected, s),
    label: r.decision.label,
    severity: r.decision.severity,
    action: r.decision.recommended_action,
    requestId: r.request_id,
    spans: r.explanation.spans ?? [],
    // Only text requests have a per-request explanation endpoint to poll.
    explainable: fromText && r.explanation.method === "pending",
  };
}

const credentials = (s: Settings) => `${s.apiBase}\n${s.apiKey}`;
const isRateLimited = (e: unknown) => e instanceof ApiError && e.status === 429;

async function moderateItems(items: ModerateItem[], s: Settings, d: Deps): Promise<ModerateReply> {
  // DECISION: the API has no batch endpoint; every item is a single call through the shared
  // queue (two in flight over all messages), so a message holds only its own items.
  const results = await Promise.all(
    items.map(async (it) => {
      try {
        const r = await d.queue.run(() => moderateText(s, it.text, d.fetch), credentials(s));
        return { id: it.id, verdict: toVerdict(r, s, true) as Verdict | null, error: null as string | null, retry: false };
      } catch (e) {
        return { id: it.id, verdict: null, error: message(e), retry: isRateLimited(e) };
      }
    }),
  );
  const reply: ModerateReply = { verdicts: {} };
  for (const r of results) if (r.verdict) reply.verdicts[r.id] = r.verdict;
  const failed = results.find((r) => r.error);
  if (failed?.error) reply.error = failed.error;
  // A comment whose request ended in a 429 is not dropped: the content script tries it again later.
  const retry = results.filter((r) => r.retry).map((r) => r.id);
  if (retry.length) reply.retry = retry;
  return reply;
}

async function explain(requestId: string, s: Settings, d: Deps): Promise<ExplainReply> {
  for (let i = 0; i < EXPLAIN_POLLS; i++) {
    try {
      const r = await getExplanation(s, requestId, d.fetch);
      if (r.status === "ready") return { explanation: r.explanation };
      if (r.status === "failed") return { explanation: null, error: "The API could not compute an explanation." };
    } catch (e) {
      return { explanation: null, error: message(e) };
    }
    await d.sleep(EXPLAIN_POLL_MS);
  }
  return { explanation: null, error: "The explanation is still being computed; try again." };
}

export async function handle(msg: Msg, d: Deps): Promise<ModerateReply | ExplainReply | ReadyReply> {
  const v = validateSettings(await d.settings());
  if (msg.type === "ready") return { ready: v.ok };
  if (!v.ok) return msg.type === "explain" ? { explanation: null, error: NOT_CONFIGURED } : { verdicts: {}, error: NOT_CONFIGURED };
  const s = v.settings;
  if (msg.type === "moderate") return moderateItems(msg.items, s, d);
  if (msg.type === "explain") return explain(msg.requestId, s, d);
  // The thread endpoint needs at least 2 messages.
  if (msg.messages.length < 2) return moderateItems(msg.messages.map((m) => ({ id: m.id, text: m.text })), s, d);
  try {
    const r = await d.queue.run(() => moderateThread(s, msg.messages, d.fetch), credentials(s));
    const reply: ModerateReply = { verdicts: {} };
    for (const m of r.messages) reply.verdicts[m.id] = toVerdict({ ...m, request_id: r.request_id }, s, false);
    return reply;
  } catch (e) {
    // Thread detection is optional (Phase 4); without it, moderate each message on its own.
    // Only "no thread detector" (404 or detector_unavailable); a 503 rate_limiter_unavailable is not that.
    if (e instanceof ApiError && (e.status === 404 || (e.status === 503 && e.type === "detector_unavailable"))) {
      return moderateItems(msg.messages.map((m) => ({ id: m.id, text: m.text })), s, d);
    }
    const reply: ModerateReply = { verdicts: {}, error: message(e) };
    if (isRateLimited(e)) reply.retry = msg.messages.map((m) => m.id);
    return reply;
  }
}

const isStr = (x: unknown): x is string => typeof x === "string";

/** Shape check for a message from outside the service worker; everything else is ignored. */
export function isMsg(m: unknown): m is Msg {
  if (!m || typeof m !== "object") return false;
  const x = m as Record<string, unknown>;
  if (x.type === "ready") return true;
  if (x.type === "explain") return isStr(x.requestId) && x.requestId.length > 0;
  if (x.type === "moderate") {
    return Array.isArray(x.items) && x.items.every((i) => i && isStr(i.id) && isStr(i.text));
  }
  if (x.type === "moderate_thread") {
    return (
      Array.isArray(x.messages) &&
      x.messages.every(
        (i) => i && isStr(i.id) && isStr(i.author_id) && isStr(i.text) && (i.reply_to === null || isStr(i.reply_to)),
      )
    );
  }
  return false;
}

/**
 * Accept only the extension's own content script or extension pages: same extension id, and either a
 * tab (content script) or a page under the extension's own origin.
 */
export function isTrustedSender(
  sender: { id?: string; url?: string; tab?: unknown },
  extensionId: string,
  extensionOrigin: string,
): boolean {
  if (!extensionId || sender.id !== extensionId) return false;
  return Boolean(sender.tab) || (typeof sender.url === "string" && sender.url.startsWith(extensionOrigin));
}
