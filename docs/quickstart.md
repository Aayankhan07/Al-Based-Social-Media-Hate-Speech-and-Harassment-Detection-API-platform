# Quickstart: moderate text in 10 minutes

> **Before you start** (filled in by the project owner before sharing):
> - Console: `$CONSOLE_URL` = ...
> - API: `$API_BASE_URL` = ...
>
> Export both in your shell first: `export API_BASE_URL=...` and `export CONSOLE_URL=...` (PowerShell: `$env:API_BASE_URL="..."`).

This API labels a text (or an image, or a conversation thread) as `hate`, `offensive`, `harassment` or `neutral` in English, Urdu and Roman Urdu, and explains which words drove the decision. It gives advice; your platform decides what to do.

## 1. Get a key

1. Open the console at `$CONSOLE_URL` and sign in (**Continue with Google**, or an email one-time sign-in link).
2. Open **Keys** (the page is titled "API keys") and choose **Create key**. Pick the environment (`test` is fine to start) and a name, then copy the key. It is shown once.
3. Export it: `export MODERATION_API_KEY=mk_test_...` (PowerShell: `$env:MODERATION_API_KEY="mk_test_..."`).

## 2. Send your first request

```bash
curl -X POST "$API_BASE_URL/v1/moderate/text" \
  -H "Authorization: Bearer $MODERATION_API_KEY" \
  -H "content-type: application/json" \
  -d '{"text": "you are all idiots", "language": "auto"}'
```

Python:

```python
import os, requests

r = requests.post(
    f"{os.environ['API_BASE_URL']}/v1/moderate/text",
    headers={"Authorization": f"Bearer {os.environ['MODERATION_API_KEY']}"},
    json={"text": "you are all idiots", "language": "auto"},
    timeout=10,
)
r.raise_for_status()
d = r.json()["decision"]
print(d["label"], d["confidence"], d["recommended_action"])
```

JavaScript (Node 18+):

```js
const res = await fetch(`${process.env.API_BASE_URL}/v1/moderate/text`, {
  method: "POST",
  headers: { Authorization: `Bearer ${process.env.MODERATION_API_KEY}`, "content-type": "application/json" },
  body: JSON.stringify({ text: "you are all idiots", language: "auto" }),
});
const { decision } = await res.json();
console.log(decision.label, decision.recommended_action);
```

`text` is 1 to 10,000 characters. `language` is optional (`auto`, `en`, `ur`, `ur-Latn`; default `auto`).

## 3. Read the response

A `200` response looks like this (the values are examples; the shape is fixed):

```json
{
  "request_id": "req_01M9XG0E7SCFDWFF2RGES0H7R8",
  "model_version": "text-xlmr-2026.12.13-f23d",
  "language_detected": "en",
  "decision": {
    "label": "harassment",
    "scores": { "hate": 0.01, "offensive": 0.02, "harassment": 0.95, "neutral": 0.02 },
    "confidence": 0.95,
    "target_groups": [],
    "policy_category": "targeted_abuse",
    "severity": "high",
    "recommended_action": "limit",
    "needs_review": false
  },
  "explanation": { "method": "pending", "spans": [], "regions": [], "normalized_text": "..." },
  "latency_ms": 84,
  "created_at": "2026-12-15T10:00:00Z"
}
```

- `decision.label`: `hate`, `offensive`, `harassment` or `neutral`; `decision.scores` has all four and `decision.confidence` is the score of the label.
- `decision.recommended_action`: `allow`, `flag`, `limit`, `remove` or `escalate`. It is advice; your platform decides.
- `decision.severity` is `none`, `low`, `medium`, `high` or `critical`; `decision.target_groups` is filled only for `hate`.
- `language_detected`: `en`, `ur` or `ur-Latn` (Roman Urdu). It is the detector's guess when you send `auto`; send `language` yourself if you already know it.
- `explanation.spans`: the words behind the decision, each `{start, end, text, weight}`. If `explanation.method` is `pending`, the spans are computed after the response: poll `GET /v1/requests/{request_id}/explanation` every 0.5 to 1 s until `status` is `ready` (or `failed`; the decision is unaffected). That call does not count against your key's rate limit (the per-address limit, when the deployment enables it, still applies). `method` is `none` when the label is `neutral` (no spans).
- Span offsets are Unicode code points into the original `text` (in JavaScript, convert from UTF-16 indices).
- `request_id` and `model_version`: quote them when reporting a problem. Do not parse `model_version`; it can change at any time.

```bash
curl "$API_BASE_URL/v1/requests/req_01M9XG0E7SCFDWFF2RGES0H7R8/explanation" \
  -H "Authorization: Bearer $MODERATION_API_KEY"
```

```json
{ "request_id": "req_01M9XG0E7SCFDWFF2RGES0H7R8", "model_version": "text-xlmr-2026.12.13-f23d",
  "status": "ready",
  "explanation": { "method": "occlusion", "spans": [ { "start": 12, "end": 18, "text": "idiots", "weight": 0.62 } ], "regions": [], "normalized_text": "..." } }
```

## 4. Handle errors

Errors are `application/problem+json` with `type`, `title`, `status`, `detail`, `instance` and `request_id` (and `errors` for a validation failure). `type` is a URL that ends in the name shown below (for example `.../errors/rate_limited`).

| status | type ends in | what to do |
| --- | --- | --- |
| 400 | `validation_error` | fix the body (for example an empty `text`); `errors` lists the fields |
| 401 | `unauthorized` / `key_revoked` | check the `Authorization: Bearer` header and the key |
| 413 | `payload_too_large` | text over 10,000 characters (image over 5 MB, thread over 200 messages) |
| 415 | `unsupported_media_type` | images must be PNG, JPEG or WEBP |
| 422 | `unsupported_language` | `language` must be `auto`, `en`, `ur` or `ur-Latn` |
| 429 | `rate_limited` | wait `Retry-After` seconds, then retry. Each key allows 60 requests per minute by default (headers `X-RateLimit-Limit`, `X-RateLimit-Remaining`). The deployment may also limit each client address (200 per minute when enabled), with the same `429` |
| 503 | `detector_unavailable` | retry later (also returned for image and thread requests when that detector is not enabled on this deployment) |
| 503 | `rate_limiter_unavailable` | retry after `Retry-After` (1 second) |

A minimal retry for `429` (a complete script; set the two environment variables from section 1):

```python
import os
import time

import requests

url = f"{os.environ['API_BASE_URL']}/v1/moderate/text"
headers = {"Authorization": f"Bearer {os.environ['MODERATION_API_KEY']}"}
body = {"text": "you are all idiots", "language": "auto"}

for _ in range(5):  # give up after 5 attempts
    r = requests.post(url, headers=headers, json=body, timeout=10)
    if r.status_code != 429:
        break
    time.sleep(int(r.headers.get("Retry-After", "1")))
r.raise_for_status()
print(r.json()["decision"]["label"])
```

## 5. Report a wrong label

```bash
curl -X POST "$API_BASE_URL/v1/feedback" -H "Authorization: Bearer $MODERATION_API_KEY" \
  -H "content-type: application/json" \
  -d '{"request_id": "req_...", "correct_label": "neutral", "note": "sarcasm"}'
```

The answer is `202` with `{"feedback_id": "fb_...", "status": "received"}`. `request_id` must be one of your own key's requests (otherwise `404`).

## 6. More

- Full reference: `$API_BASE_URL/docs`.
- Images: `POST /v1/moderate/image` (multipart `image` of at most 5 MB, optional `caption`), for example `curl -X POST "$API_BASE_URL/v1/moderate/image" -H "Authorization: Bearer $MODERATION_API_KEY" -F image=@photo.png -F caption="optional"`. The response adds `ocr_text`; `language_detected` is `und` when the image has no readable text and no caption.
- Threads: `POST /v1/moderate/thread` with 2 to 200 messages, if enabled on this deployment:

  ```bash
  curl -X POST "$API_BASE_URL/v1/moderate/thread" -H "Authorization: Bearer $MODERATION_API_KEY" \
    -H "content-type: application/json" \
    -d '{"messages": [{"id": "m1", "author_id": "u1", "text": "hello"}, {"id": "m2", "author_id": "u2", "text": "...", "reply_to": "m1"}]}'
  ```

  The response has a decision per message and a `thread` object (`harassment_score`, `pattern`, `offenders`, `targets`).
- Your usage: `GET /v1/usage`.
- Model quality, bias and the benchmark: the console **Evaluation** page (`$CONSOLE_URL/evaluation`).
- Try requests without code: the console **Playground**.
