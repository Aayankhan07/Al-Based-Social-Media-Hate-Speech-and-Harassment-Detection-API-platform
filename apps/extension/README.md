# Moderation API demo extension (Chrome, Manifest V3)

A showcase client for the moderation API. On YouTube watch pages it sends visible comments to the API and blurs those whose `recommended_action` meets your sensitivity, showing the label, severity, **Why?** (the words behind the decision) and **Show anyway**. It is a demo client, not part of the API SLA.

## Build

```bash
cd apps/extension
npm ci
npm test && npm run typecheck
npm run build        # writes dist/
```

## Install (unpacked)

1. Open `chrome://extensions`, switch on **Developer mode**, choose **Load unpacked** and select `apps/extension/dist`.
2. Open the extension's **Options**: enter the API URL, an API key from the console Keys page, a sensitivity and the languages. Only `https` URLs are accepted (`http` only for `localhost` / `127.0.0.1`). Saving asks Chrome for permission to reach that API host.
3. Open a YouTube video and scroll to the comments.

## Privacy and security

- Comment text goes only to the API URL you configure, from the extension's service worker. The extension itself does not store comment text, **but the API does**: it stores the inputs it receives (the comment text) for 30 days by default (`INPUT_RETENTION_DAYS`), unless the deployment turns storing off. Do not point the extension at an API you do not trust with the comments you read.
- The API key is kept in `chrome.storage.local` of this browser profile. The service worker reads it to call the API, and the options page reads and writes it; the content script and the YouTube page never receive it (the service worker restricts `chrome.storage.local` to trusted contexts at start-up where the browser supports it).
- Because the service worker makes the calls (with a host permission for your API URL), the API needs no CORS change for the extension.
- Thread requests carry an opaque author id (the first 16 hex characters of the SHA-256 of the visible handle), never the handle.
- Comment text is rendered with DOM text nodes, never as HTML.

## Limits

- Each comment is one `/v1/moderate/text` request. The service worker has one queue for all tabs and batches, with two requests in flight in total. The key's rate limit (60/min by default) and the per-address limit apply. A `429` pauses the whole queue for `Retry-After` (at most 30 s; 1 s when absent) and the request is tried again, up to 3 attempts; a comment that still ends in `429` stays visible and is queued again later (after 20 s, then 40 s, then 60 s, at most 3 times). The same later retry covers a reply that is lost because Chrome shut the service worker down. A `401` or `403` stops all requests until the key or URL changes; the console shows one warning (`[moderation demo] ...`).
- Each comment gets its own message to the worker, so a verdict is shown when its own request finishes.
- YouTube's page structure changes. All selectors are in `src/lib/youtube.ts` (`SELECTORS`); if comments stop being picked up, update them there.
- Reply chains with three or more new replies use `/v1/moderate/thread`. If the API answers that with 404 or 503 `detector_unavailable` (no thread detection), each message is moderated on its own.
