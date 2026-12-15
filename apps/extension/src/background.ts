import { handle, isMsg, isTrustedSender, type Deps } from "./lib/handler";
import { DEFAULTS } from "./lib/settings";
import { RequestQueue } from "./lib/queue";
import { restrictStorage } from "./lib/storage-access";
import type { Settings } from "./lib/types";

// The key is in chrome.storage.local; keep content scripts out of it (see storage-access.ts).
void restrictStorage(chrome);

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

const deps: Deps = {
  settings: async () => ({ ...DEFAULTS, ...((await chrome.storage.local.get(null)) as Partial<Settings>) }),
  fetch: globalThis.fetch.bind(globalThis),
  sleep,
  // One queue for all tabs and batches: two requests in flight, a pause on 429, a stop on 401/403.
  queue: new RequestQueue({ sleep, now: () => Date.now() }),
};

// The service worker is the only place that calls the API (host permission requested in the
// options page); comment text is held in memory only for the duration of a request.
chrome.runtime.onMessage.addListener((msg: unknown, sender, sendResponse) => {
  if (!isTrustedSender(sender, chrome.runtime.id, chrome.runtime.getURL(""))) return false;
  if (!isMsg(msg)) return false;
  handle(msg, deps).then(sendResponse, (e) => sendResponse({ verdicts: {}, error: e instanceof Error ? e.message : String(e) }));
  return true; // keep the channel open for the async reply
});
