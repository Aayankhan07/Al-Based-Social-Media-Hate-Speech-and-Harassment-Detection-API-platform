# 03 — Data model (Postgres)

All tables use `created_at timestamptz NOT NULL DEFAULT now()`. Primary keys are text ULIDs with a type prefix (`key_`, `req_`, `fb_`, `rev_`, `mv_`, `shd_`, `aud_`, `mh_`) except where noted. <!-- changed during Phase 3 --> <!-- changed during Phase 6 --> JSON columns are `jsonb`.

## users

Mirror of Supabase Auth users (one row per console account).

| column | type | notes |
| --- | --- | --- |
| id | text PK | Supabase auth uid |
| email | text unique | |
| role | text | `developer` (default) or `reviewer` or `admin` |

## api_keys

| column | type | notes |
| --- | --- | --- |
| id | text PK | `key_` + ULID |
| user_id | text FK users | |
| name | text | user label |
| environment | text | `live` or `test` |
| prefix | text unique, indexed | first 11 chars, e.g. `mk_live_8Hf` |
| key_hash | text | SHA-256 hex of full key |
| rate_limit_per_min | integer | default 60 |
| store_inputs | boolean | default true; when false raw text/images are never persisted |
| strictness | text | `low`, `medium` (default) or `high` <!-- added after Phase 7: key rules and known images --> |
| block_words, allow_words | jsonb | arrays of words set by the key's owner, default `[]` |
| revoked_at | timestamptz null | |

## requests

One row per moderation call.

| column | type | notes |
| --- | --- | --- |
| id | text PK | `req_` + ULID |
| api_key_id | text FK api_keys | |
| endpoint | text | `text`, `image`, `thread` |
| model_version | text | |
| language_requested | text | |
| language_detected | text | |
| label | text | thread: thread-level label |
| scores | jsonb | |
| confidence | real | |
| target_groups | jsonb | array |
| policy_category | text | |
| severity | text | |
| recommended_action | text | |
| needs_review | boolean | |
| explanation | jsonb | spans/regions |
| input_hash | text | SHA-256 of normalised input; always stored |
| image_phash | text null | images without a caption: 256-bit picture hash (hex), `""` when it could not be computed |
| input_text | text null | only when key.store_inputs; thread: JSON of messages |
| input_blob_uri | text null | image location when stored |
| context | jsonb null | echoed client context |
| latency_ms | integer | |

Indexes: `(api_key_id, created_at desc)`, `(needs_review, created_at)`, `(model_version)`.

Retention: `input_text` and `input_blob_uri` are nulled after 30 days by a scheduled job (`13-privacy-security.md`).

## image_matches

<!-- added after Phase 7: key rules and known images --> One row per image that a reviewer judged harmful (rules in `09-review-governance.md`, Known images). Hashes only, never the image.

| column | type | notes |
| --- | --- | --- |
| id | text PK | `img_` + ULID |
| sha256 | text unique | of the image file |
| phash | text null | 256-bit difference hash, hex |
| label, target_groups | text, jsonb | the reviewer's decision; never `neutral` |
| request_id | text, indexed | the reviewed request; `DELETE /v1/requests/{id}` removes the row |

## feedback

| column | type | notes |
| --- | --- | --- |
| id | text PK | `fb_` + ULID |
| request_id | text FK requests | |
| api_key_id | text FK api_keys | |
| correct_label | text | |
| correct_target_groups | jsonb null | |
| note | text null | ≤ 500 chars |

## review_items

| column | type | notes |
| --- | --- | --- |
| id | text PK | `rev_` + ULID |
| request_id | text FK requests unique | |
| reason | text | `low_confidence`, `severe`, `feedback`, `sampled` |
| status | text | `pending`, `agreed`, `overturned`, `skipped` |
| reviewer_id | text FK users null | |
| final_label | text null | |
| final_target_groups | jsonb null | |
| reviewer_note | text null | |
| reviewed_at | timestamptz null | |
| second_reviewer_id | text null | for agreement measurement |
| second_label | text null | |
| needs_second_review | boolean | default false; set when the first decision selects the item for a blind second review (09) <!-- added during Phase 3 --> |

Index: (status, created_at).

## model_versions

| column | type | notes |
| --- | --- | --- |
| id | text PK | `mv_` + ULID |
| detector | text | `text`, `image`, `thread`, `langid` |
| version | text unique | e.g. `text-xlmr-2026.12.05-a3f1` |
| artifact_uri | text | path or URL to ONNX/weights |
| metrics | jsonb | from `ml/eval/evaluate.py` |
| training_data_hash | text | hash of dataset manifest |
| status | text | `candidate`, `shadow`, `active`, `retired` |
| activated_at | timestamptz null | |
| retired_at | timestamptz null | |

Exactly one `active` row per detector at any time (enforced by a partial unique index).

## shadow_predictions

| column | type | notes |
| --- | --- | --- |
| id | text PK | `shd_` + ULID |
| request_id | text FK requests | |
| model_version | text | the shadow version |
| label | text | |
| scores | jsonb | |
| latency_ms | integer | |

## audit_log

<!-- added during Phase 3 -->

| column | type | notes |
| --- | --- | --- |
| id | text PK | `aud_` + ULID (ml's `register.py` writes `aud_` + a UUID hex) |
| actor_id | text | console user id, `key:<api key id>`, `cli:<os user>` or `system:purge` |
| action | text | see `09-review-governance.md`, Audit log |
| subject | text, indexed | the changed row: model version string, review item id, key id, user id, request id |
| detail | jsonb | action-specific (`from`/`to`, label, counts) |

Append-only: rows are never updated or deleted by the application.

Row-level security: the Phase 3 migration enables RLS and revokes `anon`/`authenticated` on `shadow_predictions` and `audit_log` when those Supabase roles exist (see `docs/deploy.md`).

## usage_daily (materialised by a nightly job; also computable on the fly)

| column | type |
| --- | --- |
| api_key_id | text |
| date | date |
| endpoint | text |
| label | text |
| count | integer |

PK `(api_key_id, date, endpoint, label)`.

<!-- added during Phase 6 --> Plus `created_at`. Materialised by `python -m moderation_api.cli rollup-usage` from `.github/workflows/usage-rollup.yml` every night (UTC): every day after the latest materialised `date` up to yesterday. Days are UTC calendar days of `requests.created_at`.

## rate_limit_buckets

<!-- added during Phase 6 -->

| column | type | notes |
| --- | --- | --- |
| key_id | text PK | API key id |
| tokens | real | tokens left after the last request |
| updated_s | double | epoch seconds of the last refill (wall clock of the replica) |
| allowed | boolean | whether the last request was let through (default true); lets one statement decide and report |

Used only when `RATE_LIMIT_BACKEND=postgres`; one row per key, updated by a single atomic upsert per request so replicas share one bucket.

## metrics_history

<!-- added during Phase 6 -->

| column | type | notes |
| --- | --- | --- |
| id | text PK | `mh_` + ULID or UUID hex |
| detector | text | `text` |
| model_version | text | version that served the sampled requests |
| metric | text | `drift_macro_f1` |
| value | real | |
| n | integer | labelled rows used |
| sample_date | date | day the sample was drawn |
| detail | jsonb | accuracy, per-class and per-language scores |

Unique `(detector, metric, model_version, sample_date)`; re-recording a sample replaces its row.

## Migrations

Alembic, one migration per phase at minimum. Initial migration creates all tables above except `shadow_predictions` and `usage_daily`, which arrive in Phase 3 and Phase 6.

<!-- added during Phase 6 --> The Phase 6 migration (`e7b9d3a5c1f2`) adds `usage_daily`, `rate_limit_buckets` and `metrics_history` with RLS enabled and `anon`/`authenticated` revoked on Postgres.
