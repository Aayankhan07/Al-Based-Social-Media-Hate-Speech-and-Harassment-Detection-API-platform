# 02 — API contract (v1)

Base path: `/v1`. All request and response bodies are JSON unless stated. All timestamps are ISO 8601 UTC. This file is the public contract; `apps/api/moderation_api/schemas/` must match it exactly.

## Authentication

Header: `Authorization: Bearer <api_key>`

- Key format: `mk_` + environment (`live` or `test`) + `_` + 32 base62 characters, e.g. `mk_live_8Hf3kQ...`.
- Keys are shown once at creation. Stored as SHA-256 hash plus an 11-character lookup prefix (`mk_live_8Hf`).
- Missing or malformed header → `401` `unauthorized`. Revoked key → `401` `key_revoked`.

## Rate limiting

- Per key, token bucket: `rate_limit_per_min` tokens (default 60), refilled continuously.
- Exceeded → `429` `rate_limited` with headers `Retry-After: <seconds>`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`.
- Every successful response carries `X-RateLimit-Limit` and `X-RateLimit-Remaining`.
- <!-- added during Phase 6 --> With `RATE_LIMIT_BACKEND=postgres` the bucket lives in the database and is shared by all API replicas; with `memory` (default) each process has its own bucket.
- <!-- added during Phase 6 --> With the `postgres` backend, a check that fails or takes longer than `RATE_LIMIT_TIMEOUT_S` (default 5) gives `503` `rate_limiter_unavailable` with `Retry-After: 1`; the request is never let through unchecked.
- <!-- added during Phase 7 --> A global per-client-address limit (`IP_RATE_LIMIT_PER_MIN`, default 200; `0` disables) applies to every `/v1/*` request except `OPTIONS` before authentication; exceeding it returns the same `429 rate_limited` problem with `Retry-After` (no `X-RateLimit-*` headers, which describe the key's bucket). The address is the connection address, or with `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS=N` the Nth entry from the right of `X-Forwarded-For`; IPv6 clients are bucketed by /64.
- <!-- added during Phase 6 --> With the database down only the limiter answers `503` (`rate_limiter_unavailable`); the API-key lookup on a cache miss and request logging still fail with `500`.

## Errors

Errors use RFC 9457 problem details, content type `application/problem+json`:

```json
{
  "type": "https://docs.example.com/errors/rate_limited",
  "title": "Rate limit exceeded",
  "status": 429,
  "detail": "60 requests per minute allowed for this key",
  "instance": "/v1/moderate/text",
  "request_id": "req_01J..."
}
```

| status | type | when |
| --- | --- | --- |
| 400 | `validation_error` | body fails schema; `errors` array lists fields |
| 401 | `unauthorized` / `key_revoked` | auth failure |
| 403 | `forbidden` | console user lacks the role the endpoint needs (`reviewer` or `admin`) <!-- added during Phase 3 --> |
| 409 | `conflict` | review item already decided <!-- added during Phase 3 --> |
| 409 | `promotion_blocked` | model promotion rule not met; body has `reasons: [string]` <!-- added during Phase 3 --> |
| 413 | `payload_too_large` | text > 10,000 chars, image > 5 MB, thread > 200 messages; or a request body over the size cap (below), refused before it is parsed and before authentication <!-- added during Phase 7 --> |
| 415 | `unsupported_media_type` | image not PNG/JPEG/WEBP |
| 422 | `unsupported_language` | `language` not in `auto|en|ur|ur-Latn` |
| 429 | `rate_limited` | see above |
| 500 | `internal_error` | unexpected; always logged with `request_id` |
| 503 | `detector_unavailable` | detector failed health check or timed out |
| 503 | `rate_limiter_unavailable` | `postgres` rate limiter errored or timed out; `Retry-After: 1` <!-- added during Phase 6 --> |
| 503 | `key_creation_failed` | `POST /v1/keys` drew a lookup prefix that already exists five times in a row; retry <!-- added during Phase 7 --> |

Request body cap <!-- added during Phase 7 -->: a pure ASGI middleware (`body_limit.py`) refuses an over-size body with 413 `payload_too_large` before FastAPI parses it and before the key is checked. It checks `Content-Length` and, for chunked bodies or an untrusted length, counts bytes and stops reading when the cap is passed. It sits just outside the routes and inside the per-address limiter, so the 413 carries `X-Request-Id`, CORS headers, an access-log line and HTTP metrics. Caps are derived from the settings on every request: image route `MAX_IMAGE_BYTES` x 4/3 + 64 KiB (as before); thread route `MAX_THREAD_MESSAGES` x (`MAX_TEXT_CHARS` x 12 + 2 KiB) + 64 KiB (escaped ASCII JSON spends up to 12 bytes on one astral character); every other route the larger of 256 KiB and `MAX_TEXT_CHARS` x 12 + 64 KiB. Valid requests are unaffected.

## Common response fields

Every moderation response includes:

| field | type | description |
| --- | --- | --- |
| `request_id` | string | `req_` + ULID; use in feedback and support |
| `model_version` | string | e.g. `text-xlmr-2026.12.05-a3f1` |
| `latency_ms` | integer | server-side processing time |
| `created_at` | string | timestamp |

### `Decision` object

```json
{
  "label": "hate",
  "scores": { "hate": 0.91, "offensive": 0.06, "harassment": 0.02, "neutral": 0.01 },
  "confidence": 0.91,
  "target_groups": ["religion"],
  "policy_category": "dehumanisation",
  "severity": "critical",
  "recommended_action": "remove",
  "needs_review": false
}
```

- `label`: `hate | offensive | harassment | neutral` (argmax of `scores`).
- `scores`: all four, sum to 1.0 (±0.01).
- `confidence`: equals `scores[label]`.
- `target_groups`: subset of `religion, ethnicity, nationality, gender, sexual_orientation, disability, caste, political, other`; empty unless label is `hate`. <!-- changed during Phase 2: harassment no longer carries target groups; the target head trains only on hate rationales (HateXplain) and named gender/orientation groups for a plain insult in the Phase 1 smoke test. -->
- `policy_category`: `threat | slur | dehumanisation | incitement | targeted_abuse | profanity | custom_word | unspecified | none` (see `09-review-governance.md`, Policy). `custom_word`: only the key's blocked word matched. `unspecified`: an image without a listed slur, or content flagged by high strictness or a look-alike image. <!-- added after Phase 7: image quality, key rules -->
- `severity`: `none | low | medium | high | critical`.
- `recommended_action`: `allow | flag | limit | remove | escalate`.
- `needs_review`: true when the request was routed to the review queue.
- `rules_applied`: rules that changed or decided the outcome, in order: `strictness | allow_words | block_words | known_image | similar_image`; empty when none did. `matched_words`: the key's listed words that were found. `label` and `scores` always stay the model's (except for `known_image`, where they are the reviewer's). <!-- added after Phase 7: key rules and known images -->

### `warning` (text and image responses) <!-- added after Phase 7: key rules and known images -->

`string | null`. A short, polite "are you sure?" sentence in the detected language (English when it is not `ur` or `ur-Latn`) that a client can show before its user posts; `null` when `recommended_action` is `allow`. Thread responses do not have it.

### `Explanation` object (text)

```json
{
  "method": "occlusion",
  "spans": [
    { "start": 12, "end": 19, "text": "example", "weight": 0.62 }
  ],
  "normalized_text": "..."
}
```

- `start`/`end` are character offsets into the **original** `text` (end exclusive).
<!-- added during Phase 2 --> span `start`/`end` are Unicode code point offsets into the original text (JavaScript clients must convert from UTF-16 indices).
- `weight` in [0, 1]; spans sorted by weight descending; at most 10 spans.
- `method`: `occlusion` (spans present), `none` (label is `neutral`, no spans), `pending` (spans are being computed; fetch them from `GET /v1/requests/{request_id}/explanation`), `failed` (computing them failed; the decision is unaffected), `deleted` (the stored inputs were deleted or purged; offsets and texts are gone) <!-- added during Phase 3 -->.

<!-- added during Phase 1: explanations are deferred by default (TEXT_EXPLANATIONS=deferred) because occlusion took ~1.7 s per flagged text on CPU, far over the 300 ms p95 target; the decision is returned immediately and spans follow. -->

## GET /v1/requests/{request_id}/explanation

Returns the explanation for one of the calling key's requests. Poll it after a moderation response whose `explanation.method` is `pending` (every 0.5–1 s; spans are typically ready within a few seconds). Authenticated with the API key; not counted against the rate limit.

Response `200`:

```json
{
  "request_id": "req_01J...",
  "model_version": "text-xlmr-2026.12.05-a3f1",
  "status": "pending | ready | failed",
  "explanation": { ...Explanation }
}
```

- `404 not_found` if the request does not exist or belongs to another key.

## DELETE /v1/requests/{request_id}

<!-- added during Phase 3 -->

Removes the stored inputs of one of the calling key's requests: `input_text`, `input_blob_uri`, `context` and the stored explanation (which contains the normalised text). The decision, scores and `input_hash` are kept. Authenticated with the API key; not counted against the rate limit. Response `204`. `404 not_found` if the request does not exist or belongs to another key. Recorded in the audit log.

## POST /v1/moderate/text

Request:

```json
{
  "text": "string, 1–10000 chars",
  "language": "auto | en | ur | ur-Latn   (default auto)",
  "context": { "platform": "youtube", "content_id": "abc123" }   // optional, echoed in logs
}
```

Response `200`:

```json
{
  "request_id": "req_01J...",
  "model_version": "text-xlmr-2026.12.05-a3f1",
  "language_detected": "ur-Latn",
  "decision": { ...Decision },
  "explanation": { ...Explanation },
  "latency_ms": 84,
  "created_at": "2026-12-05T10:00:00Z"
}
```

## POST /v1/moderate/image

Request: `multipart/form-data` with `image` (PNG/JPEG/WEBP, ≤ 5 MB) and optional `caption` (text field, ≤ 2,000 chars) and `language`. JSON alternative: `{ "image_base64": "...", "caption": "...", "language": "auto" }`.

Response `200`:

```json
{
  "request_id": "req_01J...",
  "model_version": "image-clip-2026.12.05-b7c2",
  "language_detected": "en",
  "ocr_text": "text found inside the image",
  "decision": { ...Decision },
  "explanation": {
    "method": "occlusion+gradcam",
    "spans": [ ...spans over ocr_text + caption ],
    "regions": [ { "x": 0.12, "y": 0.40, "w": 0.30, "h": 0.15, "weight": 0.55 } ]
  },
  "latency_ms": 640,
  "created_at": "..."
}
```

`regions` use fractions of image width/height.

<!-- added during Phase 5 -->
- `explanation.method` is `"pending"` for flagged images; spans and regions arrive via `GET /v1/requests/{id}/explanation` (method `occlusion+gradcam`), as for text.
- `language_detected` is `"und"` when the image has no readable text and no caption.
- Images are not stored; `input_hash` is the SHA-256 of the image bytes.
- A file with a valid header that cannot be decoded is `415 unsupported_media_type`.

## POST /v1/moderate/thread

Request:

```json
{
  "messages": [
    { "id": "m1", "author_id": "u1", "text": "...", "reply_to": null, "timestamp": "2026-12-05T09:00:00Z" },
    { "id": "m2", "author_id": "u2", "text": "...", "reply_to": "m1", "timestamp": "2026-12-05T09:01:00Z" }
  ],
  "language": "auto"
}
```

- 2–200 messages; `id` unique; `reply_to` null or an `id` in the list; `author_id` opaque string.

Response `200`:

```json
{
  "request_id": "req_01J...",
  "model_version": "thread-v1+text-xlmr-2026.12.05-a3f1",
  "messages": [
    { "id": "m2", "language_detected": "en", "decision": { ...Decision }, "explanation": { ...Explanation } }
  ],
  "thread": {
    "harassment_score": 0.78,
    "severity": "high",
    "recommended_action": "escalate",
    "targets": [ { "author_id": "u1", "score": 0.81, "message_ids": ["m2", "m4", "m7"] } ],
    "offenders": [ { "author_id": "u2", "score": 0.84, "message_ids": ["m2", "m4", "m7"] } ],
    "pattern": "repeated_targeting"
  },
  "latency_ms": 420,
  "created_at": "..."
}
```

`pattern`: `none | single_incident | repeated_targeting | pile_on` (see `06-thread-detector.md`).

<!-- added during Phase 4 -->
- Optional request field `context` (object, echoed into the request log). `context.display_names` maps display names to `author_id`s so `@name` mentions resolve to authors (`06-thread-detector.md`, step 2). It must be an object of strings (else 400).
- 400 `validation_error`: fewer than 2 messages, duplicate `id`, `reply_to` not in the list, `timestamp` not ISO-8601, empty `text`. 413 `payload_too_large`: more than `MAX_THREAD_MESSAGES` (200) messages, or a message over 10,000 characters.
- `messages` returns every input message, in input order. Per-message `explanation` is the text detector's synchronous explanation; deferred explanations are not computed for threads and come back as `method: "skipped"`. Per-message `decision.needs_review` equals whether the thread request was routed to review (only the thread is queued).
- `thread.edges` (optional): `[{source, target, weight, count, message_ids}]`, the directed abuse graph (weight = sum of message weights, count = non-neutral messages). The console draws it.
- `thread.severity` / `recommended_action` come from the policy engine with label `harassment` when `harassment_score >= 0.5`, else `neutral`. Threat wording in any message counts.
- A thread request counts as one request for rate limiting and usage.

## POST /v1/feedback

```json
{ "request_id": "req_01J...", "correct_label": "neutral", "correct_target_groups": [], "note": "sarcasm" }
```

- `request_id` must belong to the calling key (else 404 `not_found`).
- `correct_label` required; others optional.

Response `202`: `{ "feedback_id": "fb_01J...", "status": "received" }`.

## GET /v1/usage

Query: `from` (date), `to` (date), default last 30 days.

<!-- added during Phase 6 --> Days up to the latest materialised day are read from `usage_daily` (nightly job); later days, normally today, are counted from `requests` at request time. Days are UTC.

```json
{
  "key_prefix": "mk_live_8Hf",
  "from": "2026-11-05",
  "to": "2026-12-05",
  "days": [ { "date": "2026-12-05", "requests": 1234, "by_endpoint": { "text": 1200, "image": 30, "thread": 4 }, "by_label": { "hate": 40, "offensive": 120, "harassment": 10, "neutral": 1064 } } ],
  "total": 1234
}
```

## Key management (console-only; requires a console session, not an API key)

- `POST /v1/keys` `{ "name": "prod", "environment": "live" }` → `201` `{ "id", "name", "prefix", "key": "<shown once>", "created_at" }`
- `GET /v1/keys` → list without secrets
- `DELETE /v1/keys/{id}` → `204` (revokes)
- `PATCH /v1/keys/{id}` `{ "strictness": "low | medium | high", "block_words": [string], "allow_words": [string] }` → `200` with the key as in `GET /v1/keys`, which also returns these three fields. Every field is optional and a missing one is unchanged. At most 200 words per list, 60 characters per word; blanks and repeats are dropped; a word in both lists is a `400`. `404` for another user's key or a revoked key. Audited as `key.settings_changed` with counts, not the words. Other API processes pick the change up within `API_KEY_CACHE_SECONDS`. <!-- added after Phase 7: key rules and known images -->
- `GET /v1/me` → `{ "id", "email", "role": "developer | reviewer | admin" }` (console session; used by the console to show role pages) <!-- added during Phase 3 -->
- Key revocation is written to the audit log (`key.revoked`). <!-- added during Phase 3 -->

Console authentication: Supabase Auth JWT in `Authorization: Bearer <jwt>`; distinguished from API keys by prefix (`mk_` vs JWT).

## Review (console-only, role `reviewer` or `admin`)

<!-- added during Phase 3 -->

- `GET /v1/review/queue?limit=20` (1–50) → `{ "items": [ReviewItem] }`. Items awaiting a second review by someone other than their first reviewer come first, then `pending` items, oldest first.
  `ReviewItem`: `{ "id", "request_id", "reason", "status", "stage": "first | second", "created_at", "endpoint", "model_version", "language_detected", "input_text": string | null, "decision": Decision, "explanation": Explanation, "feedback": { "correct_label", "correct_target_groups", "note" } | null }`. `input_text` is null when the key does not store inputs or the input was deleted or purged. For `stage: "second"` items `status` is reported as `pending` so the second review stays blind. <!-- changed during Phase 3 -->
- `POST /v1/review/{id}/decision` `{ "action": "agree | overturn | skip", "label": "<label, required for overturn>", "target_groups": [], "note": "≤ 500 chars" }` → `200 { "id", "status", "stage", "final_label", "final_target_groups", "second_label" }`. `404 not_found`; `409 conflict` when the item is already decided and not awaiting this user's second review; `400 validation_error` for overturn without a label. Target groups are kept only when the final label is `hate`.
- `GET /v1/review/stats` → `{ "pending", "awaiting_second", "agreed", "overturned", "skipped", "reviewed_since_last_model", "retrain_threshold": 300, "kappa": number | null, "kappa_n" }`.

## Model versions (console-only, role `admin`)

<!-- added during Phase 3 -->

- `GET /v1/models?detector=text` → `[ModelVersion]`, newest first. `ModelVersion`: `{ "id", "detector", "version", "artifact_uri", "status": "candidate | shadow | active | retired", "metrics": {…metrics.json}, "training_data_hash", "created_at", "activated_at", "retired_at" }`.
- `GET /v1/models/{version}/shadow-report` → `{ "version", "detector", "status", "n_predictions", "agreement", "label_distribution": { "shadow": {label: share}, "active": {label: share} }, "latency_ms": { "shadow_model_p50", "shadow_model_p95", "active_request_p50", "active_request_p95" }, "review": { "n", "shadow_accuracy", "active_accuracy" }, "min_predictions": 1000, "min_agreement": 0.85 }`.
- `POST /v1/models/{version}/promote` `{ "to": "shadow | active | retired", "note": "optional override note" }` → `200 ModelVersion`. Rules in `09-review-governance.md`. `409 promotion_blocked` with `reasons: [string]` when a rule is not met; `404 not_found`.
- The same actions exist on the command line: `python -m moderation_api.cli models | promote <version> <status> [--note] | shadow-report <version>`.

<!-- added during Phase 7 -->
### GET /v1/models/active (public)

No authentication. Model card data for the console `/evaluation` page.

```json
{ "models": [ { "detector": "text", "model_version": "text-xlmr-...", "activated_at": "...", "metrics": { "...": "public metrics.json blocks" } } ] }
```

One entry per detector that has an `active` version (if several rows were ever active, the latest `activated_at` wins), sorted by detector. `metrics` holds only these top-level blocks of `metrics.json`: `version, overall, per_language, per_dataset, confusion, latency_cpu_ms, quantized, robustness, bias, benchmark`. `bias` keeps only `templates` and `jigsaw_bias` (and is dropped if it is not an object). Inside the kept blocks these keys are removed at any depth, because the evaluation writers put text samples, local paths or commands next to the numbers: `text, texts, items, examples, samples, sample, command, manifests, sessions_file, path, paths, file, artifact_uri, training_data_hash, data_hash`. So the `probes` block (hand-written probe texts), `artifact_uri`, `training_data_hash` and the benchmark run's `command` and `manifests` are never exposed; `items_sha256` and `suite_sha256` may be. `Cache-Control: public, max-age=60`. The `benchmark` block is attached with `python -m moderation_api.cli attach-metrics VERSION FILE --key benchmark [--actor ID]` (audited; the file must be a JSON object with a `systems` object and no NaN/Infinity, and `systems.ours.version` must be present and equal to `VERSION`, so a benchmark measured on another artifact cannot be attached) <!-- added during Phase 7 -->.

## Operational endpoints (no auth)

- `GET /health` → `{ "status": "ok", "detectors": { "text": "ok", "image": "ok", "thread": "ok" }, "version": "<git sha>" }`; 503 if any required detector is down.
- `GET /metrics` → Prometheus text format (Phase 6). <!-- added during Phase 6 --> HTTP metrics `http_requests_total{handler,method,status}` (status grouped as `2xx`/`4xx`/`5xx`), `http_request_duration_seconds{handler,method}` (histogram), `http_requests_inprogress{handler,method}`, plus the moderation counters listed in `11-infra-devops-observability.md`. `handler` is the route template (never a raw path or id); unmatched paths are not counted. `/metrics` and `/health` are not themselves counted. Each API replica exposes its own counters; Prometheus sums them. <!-- added during Phase 6 --> No API key is required; it exposes only counts, latencies, and label, detector and model version names, never keys, ids or text.
- `GET /docs`, `GET /openapi.json` → auto-generated.

## Versioning and compatibility

- Breaking changes require `/v2`. Adding optional fields is not breaking.
- `model_version` may change at any time; clients must not parse it.
<!-- added during Phase 3 -->
- The "every response carries `model_version`" rule applies to moderation responses. The console governance endpoints (`/v1/me`, `/v1/review/*`, `/v1/models/*`) are not moderation responses and do not carry it (review items and model-version rows report their own `model_version` where relevant).
