# 10 — Developer console and showcase clients

## Console (`apps/console/`)

Next.js (App Router), TypeScript, Tailwind CSS, shadcn/ui. Talks only to the public API (`NEXT_PUBLIC_API_BASE_URL`) and Supabase Auth. No server-side database access from the console.

### Authentication

Supabase Auth: Google sign-in or email magic link. <!-- added during Phase 1: Google sign-in, because Supabase's built-in email sender allows only a few emails per hour --> After sign-in the console holds a JWT; key-management endpoints accept it (see `02-api-contract.md`). The API verifies the JWT with the Supabase JWKS (`SUPABASE_JWT_SECRET` or JWKS URL) and upserts the `users` row.

### Pages

| route | purpose | API calls |
| --- | --- | --- |
| `/` | landing: what the API does, three code snippets (curl, Python, JS), link to docs | none |
| `/login` | Continue with Google, or magic link | Supabase |
| `/keys` | list keys (name, prefix, created, last used), create key (modal shows secret once with copy button), revoke | `GET/POST/DELETE /v1/keys` |
| `/playground` | tabs Text / Image / Thread; form → live request with the selected key → pretty response, highlighted spans over the input, region overlay on the image, thread graph (authors as nodes, edges weighted) | `/v1/moderate/*` |
| `/usage` | daily requests chart, by endpoint and by label, date range | `GET /v1/usage` |
| `/docs` | embeds the API's `/docs` (Swagger UI) and a hand-written quickstart | `/openapi.json` |
| `/evaluation` | public model card: per-language F1, confusion matrix, robustness table, bias table, latency, benchmark vs external moderators; data from `metrics.json` of the active version served by `GET /v1/models/active` (added Phase 7) | `/v1/models/active` |
| `/review` (role reviewer) | queue of `review_items`: input, model decision, explanation; buttons Agree / Overturn / Skip; agreement κ | `/v1/review/*` (added Phase 3) |
| `/admin/models` (role admin) | model versions, promote to shadow/active, roll back, retire; shadow report at `/admin/models/<version>` <!-- changed during Phase 3 --> | `/v1/models/*` (Phase 3) |

<!-- added during Phase 3 -->
The header shows "Review" for reviewers and admins and "Models" for admins, from `GET /v1/me`. `/review` shows one item at a time (input with highlighted spans, model decision, the developer's correction for feedback items, a "second review" badge), a stats line (pending, κ with n, "reviewed since the last model / 300"), and Agree / Overturn (label, target groups for hate, note) / Skip. Users without the role see how an admin grants it. Promotion buttons follow the transitions table in 09; a `409 promotion_blocked` shows its `reasons`; when low agreement is the only reason the console asks for an override note.

### UX rules

- Highlighted spans use a weight-scaled background; hovering shows the weight.
- Every response view has "Copy as curl" and "Report wrong label" (posts `/v1/feedback`).
- Keys are never stored in localStorage beyond the session; the playground asks the user to pick a key each session.
- Accessible: keyboard navigable, colour contrast ≥ 4.5:1, labels on every input.

### Tests

Vitest for utilities (span highlighting merge logic), Playwright for `/keys` create-and-revoke and `/playground` text flow against the API running with `TEXT_DETECTOR=stub`.

## Chrome extension (`apps/extension/`, Phase 7 showcase)

Manifest V3, TypeScript, no framework.

- Options page: paste an API key, choose sensitivity (`flag` and above / `limit` and above / `remove` only), choose languages.
- Content script on `youtube.com/watch*`: observe the comments container with `MutationObserver`; batch new comment texts (up to 20 per call, debounced 500 ms); call `/v1/moderate/text` per comment (threads use `/v1/moderate/thread` for a reply chain when ≥ 3 replies).
- Flagged comments get a blur overlay with the label, severity and "Why?" (shows spans) and "Show anyway".
- No storage of comment text; the key lives in `chrome.storage.local`.
- Showcase only: documented as a demo client, not part of the API SLA.
<!-- added during Phase 7 -->
Implementation notes: the options page also takes the **API URL** (the code cannot know the deployment) and requests a host permission for that origin at save time (`optional_host_permissions`, no port); only `https` (or `http://localhost` / `127.0.0.1`) is accepted. The service worker is the only component that calls the API (the content script only learns whether the extension is configured, and never sees the key), so the API's CORS stays restricted to the console. Sensitivity ranks `allow < flag < limit < remove = escalate` (unknown actions count as `flag`); the language filter uses `language_detected`. "Batch up to 20" means a batch of up to 20 comments is sent as single `/v1/moderate/text` calls (the API has no batch endpoint): the content script sends one message per comment, and the service worker runs all of them through one shared queue with two requests in flight in total. A `429` pauses the whole queue for `Retry-After` (at most 30 s) and the request is retried, up to 3 attempts; a comment that still ends in `429`, or whose reply is lost because the service worker was shut down, stays visible and is queued again later (bounded to 3 retries). A `401`/`403` stops all requests until the credentials change, with one console warning. <!-- added during Phase 7 --> The content script matches `https://www.youtube.com/*` and acts on `/watch` only (YouTube navigates without page loads). Thread messages use an opaque `author_id` (SHA-256 prefix of the handle) and `reply_to` = the top comment; when `/v1/moderate/thread` answers 404 or 503 `detector_unavailable` the messages are moderated singly. "Why?" uses the response's spans, or polls `GET /v1/requests/{id}/explanation` for pending text explanations, converting code-point offsets to UTF-16.
