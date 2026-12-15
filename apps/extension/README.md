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

- Comment text goes only to the API URL you configure, from the extension's service worker. The extension does not store comment text.
- The API key is kept in `chrome.storage.local` of this browser profile. The service worker reads it to call the API, and the options page reads and writes it; the content script and the YouTube page never receive it (the service worker restricts `chrome.storage.local` to trusted contexts at start-up where the browser supports it).
- Because the service worker makes the calls (with a host permission for your API URL), the API needs no CORS change for the extension.
- Thread requests carry an opaque author id (the first 16 hex characters of the SHA-256 of the visible handle), never the handle.
- Comment text is rendered with DOM text nodes, never as HTML.

## Limits

- Each comment is one `/v1/moderate/text` request (two in flight at a time). The key's rate limit (60/min by default) and the per-address limit apply; `429` responses are retried after `Retry-After` (waiting at most 30 s, up to 3 attempts).
- YouTube's page structure changes. All selectors are in `src/lib/youtube.ts` (`SELECTORS`); if comments stop being picked up, update them there.
- Reply chains with three or more new replies use `/v1/moderate/thread`. If the API answers that with 404 or 503 `detector_unavailable` (no thread detection), each message is moderated on its own.
