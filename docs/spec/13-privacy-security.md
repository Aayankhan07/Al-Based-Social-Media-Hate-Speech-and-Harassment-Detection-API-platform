# 13 — Privacy, ethics and security

## Data collection ethics

- Only public comments via the official YouTube Data API; no scraping of logged-in or private surfaces.
- Store comment text, video id and a salted SHA-256 hash of the author id. Never store display names, channel URLs or profile data.
- Ethics approval (or the department's equivalent) obtained before collection; the approval reference is recorded in `docs/ethics-approval.md`.
- Annotators are briefed that content is offensive; breaks are scheduled; a one-page wellbeing note is in `ml/label/guideline.md`.
- Raw and labelled data are never committed; only manifests (hashes, counts) are.

## Data handling in the API

- `input_text` / `input_blob_uri` stored only when `api_keys.store_inputs = true` (default true, documented; developers can turn it off per key).
- Retention: a scheduled job (`python -m moderation_api.cli purge-inputs`, run daily by the host's cron or GitHub Actions schedule) nulls `input_text` and deletes blobs older than `INPUT_RETENTION_DAYS` (30). Review items keep their text until reviewed, then follow the same rule.
- `input_hash` is kept indefinitely for deduplication and abuse analysis; it cannot be reversed.
- Deletion: `DELETE /v1/requests/{id}` (Phase 3) removes stored inputs for a request owned by the key.
<!-- added during Phase 3 -->
- With `store_inputs = false` the stored explanation is redacted too (`normalized_text` null, span `text` empty; offsets kept).
- The purge keeps inputs of review items that are pending or awaiting a second review, and of items reviewed within the last `INPUT_RETENTION_DAYS`; it also clears the client `context` and replaces the stored explanation with `{"method": "deleted"}` (the same fields `DELETE` clears). A request deleted while its review item awaits a second review no longer needs one (`needs_second_review` is cleared), so a text-less label never enters kappa. It runs daily from `.github/workflows/purge-inputs.yml` (repository secret `DATABASE_URL`) and writes one `inputs.purged` audit row per run.
<!-- added during Phase 3 -->
- Reviewed text exported for retraining (`data/processed/review_*.jsonl` and datasets built from it) leaves the database's retention scope, so `DELETE` and the purge do not reach it. To remove a request from training data, the owner deletes its `review:<request_id>` record from the JSONL before the next training run.
- Free-text `Feedback.note` and `ReviewItem.reviewer_note` are not cleared by `DELETE` or the purge.
- Logs never contain raw text at `INFO`; `DEBUG` is disabled in `prod`.

## Security

- API keys: random 32 base62 chars (≈190 bits); stored as SHA-256; compared in constant time; shown once.
- Console JWTs verified against Supabase; roles enforced server-side on every `/v1/keys`, `/v1/review`, `/v1/models` call.
- Rate limiting per key; global per-IP limit (`200/min`) in front of auth to blunt key-guessing.
  <!-- added during Phase 7 --> Implemented as `IpRateLimitMiddleware` on `/v1/*` (`IP_RATE_LIMIT_PER_MIN`, `0` disables), innermost in the middleware stack so its 429s carry `X-Request-Id` and CORS headers, appear in the access log and count in `rate_limited_total`. Buckets are kept per process (with N replicas the effective limit is up to N x 200), bounded to 10,000 addresses with least-recently-used eviction. The key is the connection address; `X-Forwarded-For` is ignored unless `IP_RATE_LIMIT_TRUSTED_PROXY_HOPS=N` (> 0), which takes the Nth entry from the right (never the left-most, which a client controls); too few entries or an invalid address fall back to the connection address. IPv6 is bucketed by /64, IPv4-mapped IPv6 as IPv4. uvicorn's proxy-header handling runs first and trusts only `FORWARDED_ALLOW_IPS` (default `127.0.0.1`); it must never be set to `*` (see `docs/deploy.md`). The address is never logged. Behind a proxy that hides client addresses all callers share one bucket, and a server-side caller (a customer backend, k6 from one machine) shares one address for all its traffic (the console calls the API from the user's browser, so its users do not); see the deploy procedure in `docs/deploy.md` section 3.
- Input limits enforced before any model call (text 10,000 chars, image 5 MB and dimension cap 4096×4096, thread 200 messages); images are re-decoded with Pillow and never passed raw to OCR.
- No LLM prompt injection surface in v1 (no LLM in the request path). If an LLM is added later, inputs are wrapped as data, never as instructions, and outputs are schema-validated.
- Dependencies pinned (`pip-compile` lock in `apps/api/requirements.lock`); `pip-audit` and `npm audit` run weekly in CI.
- Secrets only via environment; `.env` ignored; CI secrets in GitHub encrypted secrets.
- CORS restricted to the console origin; API docs public (no secrets in examples).
- Containers run as non-root; read-only artifact mount.
- Security review checklist (OWASP API Top 10) completed and recorded in `docs/security-review.md` in Phase 7.

## Fairness and transparency

- Identity-term FPR per group published (08).
- Every decision explains itself (spans/regions); `recommended_action` is advisory and documented as such; the API never takes an action itself.
- Known limitations stated on the model card and the console landing page.
