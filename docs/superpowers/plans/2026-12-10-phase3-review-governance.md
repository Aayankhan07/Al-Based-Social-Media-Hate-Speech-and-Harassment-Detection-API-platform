# Phase 3 — Human Review and Governance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the loop between the model and people: a review queue with Agree / Overturn / Skip and blind second reviews (Cohen's κ), feedback routed into the queue, an export of reviewed items for retraining, a model registry with `candidate → shadow → active → retired` promotion rules, a shadow runner, `ENFORCE_ACTIVE_VERSION`, an audit log for every state change, `DELETE /v1/requests/{id}` and a daily retention purge.

**Architecture:** One Alembic migration adds `shadow_predictions`, `audit_log`, `review_items.needs_second_review` and the "one active version per detector" partial unique index (and locks the new tables away from Supabase's Data API). Business rules live in small services under `apps/api/moderation_api/services/` (`audit`, `agreement`, `review`, `governance`, `shadow`, `retention`); thin routers (`me`, `review`, `models`, `requests`) and the CLI (`set-role`, `models`, `promote`, `shadow-report`, `purge-inputs`) call them, so the console and the command line enforce identical rules. A shadow text detector is configured at deploy time (`SHADOW_TEXT_DETECTOR`), loaded next to the active one, and scores every live text request in a background task. `ml/` gains `export_review.py` and review-item weights in `finetune_xlmr.py`; `register.py` writes an audit row. The console gets `/review`, `/admin/models` and `/admin/models/<version>`, shown by role.

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2, Alembic, pytest (SQLite in memory locally, Postgres 16 in CI); PyTorch (training weights only); Next.js 16 (App Router), TypeScript, Tailwind, Vitest, Playwright; GitHub Actions (scheduled purge).

## Global Constraints

- Review statuses `pending | agreed | overturned | skipped`; reasons `low_confidence | severe | feedback | sampled` (spec 03).
- Model statuses `candidate | shadow | active | retired`; exactly one `active` row per detector (spec 03, partial unique index).
- Promotion to `active` (spec 09, verbatim): "≥ 1,000 shadow predictions, agreement ≥ 85% or an explicit override note, no metric in `metrics.json` worse than the active version by more than 2 points, robustness and bias suites within thresholds."
- "Previous active → `retired`; rollback = promote the retired version back to active (artifacts are kept)." (spec 09)
- "Every 10th item is also shown to a second reviewer (`second_reviewer_id`) to measure agreement; Cohen's κ shown on the review dashboard." (spec 09)
- Retraining trigger: "manual, when ≥ 300 new reviewed items exist (counter on the review dashboard)"; overturned items weigh 2.0 (spec 09).
- `ENFORCE_ACTIVE_VERSION=true` in production: "it refuses to start if the loaded artifact's `version.txt` is not the `active` row" (spec 09).
- Audit log: "Every state change in `model_versions`, every review decision and every key revocation is written to `audit_log(id, actor_id, action, subject, detail jsonb, created_at)`" (spec 09).
- Retention: `INPUT_RETENTION_DAYS` = 30; "Review items keep their text until reviewed, then follow the same rule" (spec 13). Deletion: `DELETE /v1/requests/{id}` "removes stored inputs for a request owned by the key" (spec 13).
- Roles `developer` (default) / `reviewer` / `admin`, enforced server-side on every `/v1/keys`, `/v1/review`, `/v1/models` call (spec 13).
- Errors are RFC 9457 problem+json (spec 02). Every moderation response carries `model_version`.
- New Postgres tables get RLS enabled and `anon`/`authenticated` revoked (docs/deploy.md); this migration does it itself when those Supabase roles exist.
- Tests run offline: SQLite in memory (`make test`), stub detectors only, no network, no model weights. CI repeats the API tests on Postgres 16 (`TEST_DATABASE_URL`), so SQL must be portable (no SQLite-only or Postgres-only functions in services).
- Never commit `.env`, datasets, exported review JSONL, model weights or raw comments. Only code, docs, spec notes and `ml/data/manifests/*.sha256` are committed. Check `git status` before every commit.
- Spec changes are marked `<!-- added during Phase 3 -->` (or `<!-- changed during Phase 3 -->`) and land in the task that implements them. Ambiguities get a one-line `# DECISION:` comment.
- Do not invent numbers or URLs. Unknown values are written as **pending** or "unknown".
- Console (Next.js 16): `apps/console/AGENTS.md` applies — read the relevant guide in `apps/console/node_modules/next/dist/docs/` before writing Next code. With `cacheComponents: true`, a client hook reading runtime URL data (`useParams` on a route without `generateStaticParams`) must sit inside `<Suspense>` (`docs/app/api-reference/functions/use-params.md`).
- Shell: Windows Git Bash from the repo root unless a step says otherwise; quote paths; virtualenvs are `apps/api/.venv` and `ml/.venv` (`.venv/Scripts/python`).
- Definition of done per task: tests pass (`make test` for the API, `make ml-test` for ml, `npm test` + `npm run typecheck` + `npx eslint src` for the console), `make lint` passes (run `make fmt` first), plan checkbox ticked, commit made.

## Ordering and branch

Phase 2 (`2026-12-10-phase2-robustness-bias.md`) is executed first. It edits `apps/api/moderation_api/routers/moderate.py`, `policy.py`, `detectors/text_onnx.py`, `ml/moderation_ml/train/finetune_xlmr.py` and specs 02/05/08/09. Phase 3 touches three of those files with small, local edits (Tasks 8 and 12 and spec notes). Work on a branch `phase3-review-governance` created from the tip of the Phase 2 branch (or from `main` once Phase 2 is merged). Where a Phase 3 step shows a whole function that Phase 2 also changed, keep Phase 2's lines and add only the lines this plan marks as new.

## Owner-only steps

Everything in Tasks 1–15 runs offline and can be done by agents overnight. These steps cannot:

| task | what the owner does | why an agent cannot |
| --- | --- | --- |
| 16.1 | Merge Phase 3 to `main` so the Space redeploys (the migration runs at container start); check the Supabase advisor shows the two new tables as "RLS enabled, no policy" | GitHub/HF/Supabase accounts |
| 16.2 | Register the current text artifact (and the image artifact, if `IMAGE_DETECTOR=clip`), promote each to `active` (bootstrap), then set `ENFORCE_ACTIVE_VERSION=true` on the Space | production `DATABASE_URL`, Space settings |
| 16.3 | Add the repository secret `DATABASE_URL` (Supabase pooler URI) so `.github/workflows/purge-inputs.yml` can run; run it once by hand | GitHub secrets |
| 16.4 | Grant roles (`set-role`), recruit a second reviewer, and review ≥ 300 items in `/review` | human judgement; the exit criterion needs real reviews |
| 16.5 | Generate traffic (`scripts/replay_texts.py` with collected public comments) so the queue fills and the shadow window reaches ≥ 1,000 predictions | production key, data on the laptop |
| 16.6–16.10 | Export → retrain on Kaggle → evaluate → register candidate → upload `versions/<v>/` and `text-shadow/` → set `SHADOW_TEXT_DETECTOR=onnx` → promote to shadow → wait for ≥ 1,000 → read the shadow report → promote to active → swap `text/` → test rollback | Kaggle GPU, HF write token, Space settings |

How many live requests per day the API receives is unknown, so how long the shadow window takes is unknown.

## Decisions taken in this plan (spec changes land in the task that implements them)

1. **Second-review selection.** An item is selected for a second review deterministically from its id (`sha256(id)` modulo 10 = 0, about every 10th item, reproducible), decided when the first decision is made and stored in a new column `review_items.needs_second_review`. The second reviewer is a different user and does not see the first reviewer's decision; κ is computed on labels only (Task 3, 4; spec 03, 09).
2. **Roles are ranked**: `admin` ⊃ `reviewer` ⊃ `developer`. Roles are granted with `python -m moderation_api.cli set-role` (audited); there is no role UI (Task 2).
3. **Skip** on a first review sets status `skipped` and removes the item from the queue; on a second review it only drops the item from the agreement sample (Task 4).
4. **Overturn and target groups.** Target groups are stored only when the final label is `hate` (consistent with Phase 2's spec 02 change). For feedback items the Overturn form is prefilled with the developer's correction (Tasks 4, 13).
5. **Shadow models are configured, not hot-loaded.** `SHADOW_TEXT_DETECTOR` / `SHADOW_TEXT_MODEL_PATH` load a second text detector at start; promotion in the database does not load or unload models. Only the text detector has a shadow in this phase (Task 8, spec 09).
6. **Transitions.** `candidate → shadow` (one shadow per detector), `shadow → active` (gates), `candidate → active` only when the detector has no active version (bootstrap), `retired → active` only for a version that was active before (rollback, no gates), `candidate|shadow → retired`. The active version cannot be retired directly (Task 6, spec 09).
7. **"Worse by more than 2 points"** = any `macro_f1` under `overall`, `per_language.*` or `per_dataset.*` of the active version's `metrics.json` that is more than 0.02 higher than the candidate's, or missing from the candidate. The robustness and bias suites (`robustness.passed`, `bias.templates.passed`, Phase 2 keys) are required for `detector = "text"` only (Task 6).
8. **Shadow report latency** compares shadow model time with the active request's `latency_ms` (whole request); the report labels them so (Task 6).
9. **Retention.** Purge keeps inputs of items still pending (first or second review) and of items reviewed within the last 30 days; purge and deletion also replace the stored explanation (which holds `normalized_text` and span texts) with `{"method": "deleted"}`. Keys with `store_inputs=false` now get explanations stored without text (this closes a Phase 1 gap where the text survived in `explanation`) (Task 5, spec 02, 13).
10. **Deletion also clears `context`** (client-supplied data) (Task 5).
11. **Export is incremental**: `export_review.py` skips request ids already in `data/processed/review_*.jsonl`, keeps only `endpoint = 'text'` items in `en|ur|ur-Latn`, drops texts that duplicate a dev/test record, marks every record `split = "train"`, and keeps `source_label` = review status so `finetune_xlmr.py` can weight overturned items 2.0 without a schema change (Task 11).
12. **Retrain counter** = reviewed (`agreed`/`overturned`) text items with stored input, reviewed after the newest `text` row in `model_versions` (Task 4).
13. **Audit actions**: `model.registered`, `model.status_changed`, `review.decided`, `key.revoked`, `user.role_changed`, `request.inputs_deleted`, `inputs.purged` (spec 09 list plus role changes, deletions and purges, which are state changes too).
14. **New error types**: `403 forbidden`, `409 conflict`, `409 promotion_blocked` (problem body carries `reasons`) (Tasks 2, 7; spec 02).
15. **Console governance endpoints** (`/v1/me`, `/v1/review/*`, `/v1/models/*`) use the console JWT like `/v1/keys`; review items carry the request's `model_version`.
16. **Traffic for the exit cycle** comes from `apps/api/scripts/replay_texts.py` (owner runs it with collected public comments); no synthetic data is created by agents (Task 15).

---

## File structure

```
apps/api/
  moderation_api/db/models.py                         ShadowPrediction, AuditLog, ReviewItem.needs_second_review, one-active index (modify)
  moderation_api/db/migrations/versions/c4d2e8f1a9b3_phase3_governance.py
  moderation_api/errors.py                            forbidden/conflict/promotion_blocked, ApiError.extra (modify)
  moderation_api/auth_console.py                      ROLE_RANK, require_role, require_reviewer, require_admin (modify)
  moderation_api/settings.py                          shadow_text_detector, shadow_text_model_path (modify)
  moderation_api/main.py                              routers me/review/models, ENFORCE_ACTIVE_VERSION check (modify)
  moderation_api/cli.py                               set-role, models, promote, shadow-report, purge-inputs (modify)
  moderation_api/detectors/stub.py                    optional version override (modify)
  moderation_api/detectors/registry.py                shadow detectors, versions() (modify)
  moderation_api/routers/me.py                        GET /v1/me
  moderation_api/routers/review.py                    /v1/review/queue, /{id}/decision, /stats
  moderation_api/routers/models.py                    /v1/models, /{version}/promote, /{version}/shadow-report
  moderation_api/routers/requests.py                  DELETE /v1/requests/{id} (modify)
  moderation_api/routers/keys.py                      audit key revocation (modify)
  moderation_api/routers/moderate.py                  schedule shadow scoring (modify, 2 lines)
  moderation_api/schemas/me.py review.py models.py
  moderation_api/services/audit.py                    write_audit
  moderation_api/services/agreement.py                selected_for_second_review, cohen_kappa
  moderation_api/services/review.py                   queue, item_out, decide, stats
  moderation_api/services/governance.py               gates, shadow_report, promote, version_problems
  moderation_api/services/shadow.py                   run_shadow
  moderation_api/services/retention.py                redact_explanation, scrub_request, purge_inputs
  moderation_api/services/logging.py                  redact explanation when store_inputs=false (modify)
  moderation_api/services/explanations.py             never overwrite a deleted explanation (modify)
  scripts/fetch_artifacts.py                          text-shadow/ (modify)
  scripts/replay_texts.py                             owner traffic tool
  tests/helpers_governance.py                         shared builders
  tests/test_governance_models.py test_roles.py test_agreement.py test_review_api.py test_retention.py
  tests/test_governance.py test_models_api.py test_shadow.py test_enforce_version.py test_replay_texts.py
  tests/test_migrations.py test_cli.py test_fetch_artifacts.py test_detectors.py (modify)
  tests/conftest.py                                   console_headers fixture (modify)
ml/
  moderation_ml/export/register.py                    audit row, --actor (modify)
  moderation_ml/data/export_review.py                 reviewed items → data/processed/review_<date>.jsonl
  moderation_ml/train/finetune_xlmr.py                per-sample weights (modify)
  tests/test_register.py test_export_review.py test_review_weight.py
apps/console/
  src/lib/types.ts api.ts (modify); src/lib/roles.ts review.ts models.ts use-me.ts (+ tests)
  src/components/role-gate.tsx role-links.tsx review-queue.tsx models-table.tsx shadow-report.tsx
  src/app/layout.tsx (modify); src/app/review/page.tsx; src/app/admin/models/page.tsx; src/app/admin/models/[version]/page.tsx
  e2e/seed_governance.py e2e/review.spec.ts e2e/models.spec.ts; playwright.config.ts (modify)
.github/workflows/purge-inputs.yml
docs/deploy.md (modify), docs/phase-reports/phase3.md, docs/superpowers/plans/README.md (modify)
docs/spec/02 03 09 10 13 (notes)
```

---

## Track A — Data model

### Task 1: Phase 3 migration and models

**Files:**
- Modify: `apps/api/moderation_api/db/models.py`, `apps/api/tests/test_migrations.py`, `docs/spec/03-data-model.md`
- Create: `apps/api/moderation_api/db/migrations/versions/c4d2e8f1a9b3_phase3_governance.py`, `apps/api/tests/helpers_governance.py`, `apps/api/tests/test_governance_models.py`

**Interfaces:**
- Produces: ORM classes `ShadowPrediction(id, request_id, model_version, label, scores, latency_ms, created_at)`, `AuditLog(id, actor_id, action, subject, detail, created_at)`; `ReviewItem.needs_second_review: bool` (default `False`); index `uq_model_versions_one_active`; Alembic revision `c4d2e8f1a9b3` (down `ee393adf1729`). Test helpers `make_request(rid, *, label="hate", api_key_id="key_test", model_version="text-active", input_text="some text", created_at=None, latency_ms=50, endpoint="text") -> RequestRecord` and `flag(client, auth, text="you stubhate them") -> str` (request id of a flagged, queued request).

- [x] **Step 1: Write the failing tests**

`apps/api/tests/helpers_governance.py`:

```python
"""Shared builders for Phase 3 tests (review, governance, retention)."""

from datetime import datetime

from moderation_api.db.models import RequestRecord

SCORES = {"hate": 0.9, "offensive": 0.03, "harassment": 0.03, "neutral": 0.04}


def make_request(
    rid: str,
    *,
    label: str = "hate",
    api_key_id: str = "key_test",
    model_version: str = "text-active",
    input_text: str | None = "some text",
    created_at: datetime | None = None,
    latency_ms: int = 50,
    endpoint: str = "text",
) -> RequestRecord:
    row = RequestRecord(
        id=rid,
        api_key_id=api_key_id,
        endpoint=endpoint,
        model_version=model_version,
        language_requested="auto",
        language_detected="en",
        label=label,
        scores=SCORES,
        confidence=0.9,
        target_groups=[],
        policy_category="slur",
        severity="high",
        recommended_action="limit",
        needs_review=False,
        explanation={"method": "none", "spans": [], "regions": [], "normalized_text": input_text},
        input_hash="h",
        input_text=input_text,
        latency_ms=latency_ms,
    )
    if created_at is not None:
        row.created_at = created_at
    return row


def flag(client, auth, text: str = "you stubhate them") -> str:
    """Moderate a text the stub labels hate/critical, so it lands in the review queue."""
    r = client.post("/v1/moderate/text", json={"text": text}, headers=auth)
    assert r.status_code == 200, r.text
    return r.json()["request_id"]
```

`apps/api/tests/test_governance_models.py`:

```python
import pytest
from sqlalchemy.exc import IntegrityError

from moderation_api.db.models import AuditLog, ModelVersion, ReviewItem, ShadowPrediction
from tests.helpers_governance import make_request


def test_shadow_prediction_and_audit_rows(db, api_key):
    db.add(make_request("req_1"))
    db.commit()
    db.add(
        ShadowPrediction(
            id="shd_1",
            request_id="req_1",
            model_version="text-b",
            label="neutral",
            scores={"neutral": 1.0},
            latency_ms=12,
        )
    )
    db.add(
        AuditLog(
            id="aud_1",
            actor_id="u_admin",
            action="model.status_changed",
            subject="text-b",
            detail={"from": "candidate", "to": "shadow"},
        )
    )
    db.commit()
    assert db.get(ShadowPrediction, "shd_1").created_at is not None
    assert db.get(AuditLog, "aud_1").detail["to"] == "shadow"


def test_second_review_flag_defaults_false(db, api_key):
    db.add(make_request("req_2"))
    db.add(ReviewItem(id="rev_1", request_id="req_2", reason="severe"))
    db.commit()
    assert db.get(ReviewItem, "rev_1").needs_second_review is False


def test_one_active_version_per_detector(db):
    db.add_all(
        [
            ModelVersion(id="mv_1", detector="text", version="t1", artifact_uri="x", status="active"),
            ModelVersion(id="mv_2", detector="image", version="i1", artifact_uri="x", status="active"),
            ModelVersion(id="mv_3", detector="text", version="t2", artifact_uri="x", status="retired"),
        ]
    )
    db.commit()
    db.add(ModelVersion(id="mv_4", detector="text", version="t3", artifact_uri="x", status="active"))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()
```

In `apps/api/tests/test_migrations.py` add `import io` at the top of the imports, then append:

```python
PHASE3 = "c4d2e8f1a9b3"


def test_phase3_upgrade_and_downgrade(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'p3.sqlite').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    cfg = Config(str(API_DIR / "alembic.ini"))
    try:
        command.upgrade(cfg, "head")
        insp = inspect(create_engine(url))
        assert {"shadow_predictions", "audit_log"} <= set(insp.get_table_names())
        assert "needs_second_review" in {c["name"] for c in insp.get_columns("review_items")}
        assert "uq_model_versions_one_active" in {i["name"] for i in insp.get_indexes("model_versions")}
        command.downgrade(cfg, "ee393adf1729")
        insp = inspect(create_engine(url))
        assert "audit_log" not in insp.get_table_names()
        assert "needs_second_review" not in {c["name"] for c in insp.get_columns("review_items")}
    finally:
        get_settings.cache_clear()


def test_phase3_postgres_sql_locks_down_new_tables(monkeypatch):
    # Offline (--sql) mode: renders the Postgres DDL without a server.
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/x")
    get_settings.cache_clear()
    buf = io.StringIO()
    try:
        command.upgrade(
            Config(str(API_DIR / "alembic.ini"), output_buffer=buf), f"ee393adf1729:{PHASE3}", sql=True
        )
    finally:
        get_settings.cache_clear()
    sql = buf.getvalue()
    assert "ALTER TABLE public.audit_log ENABLE ROW LEVEL SECURITY" in sql
    assert "REVOKE ALL ON public.shadow_predictions, public.audit_log FROM anon, authenticated" in sql
    assert "WHERE status = 'active'" in sql
```

- [x] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_governance_models.py tests/test_migrations.py -q`
Expected: FAIL — `ImportError: cannot import name 'AuditLog'` and alembic "Can't locate revision identified by 'c4d2e8f1a9b3'".

- [x] **Step 3: Implement the models**

In `apps/api/moderation_api/db/models.py` add `false` and `text` to the `sqlalchemy` import list (keep it sorted: `..., String, Text, false, func, text,`). In `ReviewItem` add the column after `second_label` and a table index:

```python
    second_label: Mapped[str | None] = mapped_column(String, nullable=True)
    # Phase 3: chosen for a blind second review when the first decision is made (spec 09).
    needs_second_review: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=false()
    )
    created_at: Mapped[datetime] = _ts()

    __table_args__ = (Index("ix_review_items_status_created", "status", "created_at"),)
```

In `ModelVersion` add after `created_at`:

```python
    __table_args__ = (
        # Exactly one active version per detector (spec 03).
        Index(
            "uq_model_versions_one_active",
            "detector",
            unique=True,
            postgresql_where=text("status = 'active'"),
            sqlite_where=text("status = 'active'"),
        ),
    )
```

Append two classes:

```python
class ShadowPrediction(Base):
    __tablename__ = "shadow_predictions"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"))
    model_version: Mapped[str] = mapped_column(String, index=True)
    label: Mapped[str] = mapped_column(String)
    scores: Mapped[dict] = mapped_column(JSON)
    latency_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = _ts()


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    actor_id: Mapped[str] = mapped_column(String)
    action: Mapped[str] = mapped_column(String)
    subject: Mapped[str] = mapped_column(String, index=True)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = _ts()
```

- [x] **Step 4: Write the migration**

`apps/api/moderation_api/db/migrations/versions/c4d2e8f1a9b3_phase3_governance.py`:

```python
"""phase 3: review and governance

Revision ID: c4d2e8f1a9b3
Revises: ee393adf1729
Create Date: 2026-12-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c4d2e8f1a9b3"
down_revision: str | Sequence[str] | None = "ee393adf1729"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ACTIVE = sa.text("status = 'active'")


def upgrade() -> None:
    op.create_table(
        "shadow_predictions",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("request_id", sa.String(), nullable=False),
        sa.Column("model_version", sa.String(), nullable=False),
        sa.Column("label", sa.String(), nullable=False),
        sa.Column("scores", sa.JSON(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(["request_id"], ["requests.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_shadow_predictions_model_version"), "shadow_predictions", ["model_version"]
    )
    op.create_table(
        "audit_log",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("actor_id", sa.String(), nullable=False),
        sa.Column("action", sa.String(), nullable=False),
        sa.Column("subject", sa.String(), nullable=False),
        sa.Column("detail", sa.JSON(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_audit_log_subject"), "audit_log", ["subject"])
    op.add_column(
        "review_items",
        sa.Column("needs_second_review", sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    op.create_index("ix_review_items_status_created", "review_items", ["status", "created_at"])
    op.create_index(
        "uq_model_versions_one_active",
        "model_versions",
        ["detector"],
        unique=True,
        postgresql_where=ACTIVE,
        sqlite_where=ACTIVE,
    )
    if op.get_context().dialect.name == "postgresql":
        _lock_down_postgres()


def _lock_down_postgres() -> None:
    # Supabase serves public tables through its Data API. The API connects as the table owner,
    # so RLS without policies plus revoking anon/authenticated closes that path (docs/deploy.md).
    # Plain Postgres (local Docker, CI) has no anon role, hence the guard.
    for table in ("shadow_predictions", "audit_log"):
        op.execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY")
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') "
        "AND EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN "
        "REVOKE ALL ON public.shadow_predictions, public.audit_log FROM anon, authenticated; "
        "END IF; END $$;"
    )


def downgrade() -> None:
    op.drop_index("uq_model_versions_one_active", table_name="model_versions")
    op.drop_index("ix_review_items_status_created", table_name="review_items")
    with op.batch_alter_table("review_items") as batch:
        batch.drop_column("needs_second_review")
    op.drop_index(op.f("ix_audit_log_subject"), table_name="audit_log")
    op.drop_table("audit_log")
    op.drop_index(op.f("ix_shadow_predictions_model_version"), table_name="shadow_predictions")
    op.drop_table("shadow_predictions")
```

- [x] **Step 5: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_governance_models.py tests/test_migrations.py tests/test_db_models.py -q`
Expected: PASS. Then `make test` (all API tests) — PASS.

- [x] **Step 6: Spec 03**

In `docs/spec/03-data-model.md`:
- In the first paragraph's prefix list add `aud_`: "(`key_`, `req_`, `fb_`, `rev_`, `mv_`, `shd_`, `aud_`)" and append `<!-- changed during Phase 3 -->`.
- In the `review_items` table add the row `| needs_second_review | boolean | default false; set when the first decision selects the item for a blind second review (09) <!-- added during Phase 3 --> |` and below the table: `Index: (status, created_at).`
- After the `shadow_predictions` table add:

```markdown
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
```

- [x] **Step 7: Commit**

```bash
git add apps/api/moderation_api/db/models.py apps/api/moderation_api/db/migrations/versions/c4d2e8f1a9b3_phase3_governance.py apps/api/tests/helpers_governance.py apps/api/tests/test_governance_models.py apps/api/tests/test_migrations.py docs/spec/03-data-model.md
git commit -m "feat(api): phase 3 migration: shadow_predictions, audit_log, second-review flag, one active version"
```

---

## Track B — Roles, audit and review

### Task 2: Audit helper, roles, `GET /v1/me`, audited key revocation, `set-role`

**Files:**
- Create: `apps/api/moderation_api/services/audit.py`, `apps/api/moderation_api/routers/me.py`, `apps/api/moderation_api/schemas/me.py`, `apps/api/tests/test_roles.py`
- Modify: `apps/api/moderation_api/errors.py`, `apps/api/moderation_api/auth_console.py`, `apps/api/moderation_api/routers/keys.py`, `apps/api/moderation_api/main.py`, `apps/api/moderation_api/cli.py`, `apps/api/tests/conftest.py`, `apps/api/tests/test_cli.py`, `docs/spec/02-api-contract.md`

**Interfaces:**
- Consumes: `AuditLog` (Task 1).
- Produces: `write_audit(db, *, actor_id: str, action: str, subject: str, detail: dict | None = None) -> None` (stages a row; the caller commits); `ROLE_RANK: dict[str, int]`; `require_role(role: str) -> Callable[..., User]`; module-level dependencies `require_reviewer`, `require_admin`; `ApiError(status, type_, detail, headers=None, extra=None)` whose `extra` keys are merged into the problem body; `GET /v1/me → MeOut(id, email, role)`; CLI `set-role --id ID --role {developer,reviewer,admin} [--email E] [--actor A]` and helper `_default_actor() -> str`; test fixture `console_headers(user_id="u_reviewer", role="reviewer") -> dict`.

- [x] **Step 1: Write the failing tests**

Append to `apps/api/tests/conftest.py`:

```python
@pytest.fixture
def console_headers(settings, db):
    """Build console (JWT) headers for a user with a role; creates the user if needed."""
    import jwt

    from moderation_api.db.models import User

    settings.supabase_jwt_secret = "test-secret"

    def make(user_id: str = "u_reviewer", role: str = "reviewer") -> dict:
        if db.get(User, user_id) is None:
            db.add(User(id=user_id, email=f"{user_id}@example.com", role=role))
            db.commit()
        tok = jwt.encode(
            {"sub": user_id, "email": f"{user_id}@example.com", "aud": "authenticated"},
            "test-secret",
            algorithm="HS256",
        )
        return {"Authorization": f"Bearer {tok}"}

    return make
```

`apps/api/tests/test_roles.py`:

```python
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from moderation_api.auth_console import require_role
from moderation_api.db.models import AuditLog, User
from moderation_api.errors import ApiError, register_error_handlers


def test_me_returns_role(client, console_headers):
    r = client.get("/v1/me", headers=console_headers("u_admin", "admin"))
    assert r.status_code == 200
    assert r.json() == {"id": "u_admin", "email": "u_admin@example.com", "role": "admin"}


def test_me_needs_console_session(client, auth):
    assert client.get("/v1/me", headers=auth).status_code == 401


def test_require_role_ranks_admin_above_reviewer():
    dep = require_role("reviewer")
    assert dep(user=User(id="a", email="a", role="admin")).id == "a"
    assert dep(user=User(id="r", email="r", role="reviewer")).id == "r"
    with pytest.raises(ApiError) as e:
        dep(user=User(id="d", email="d", role="developer"))
    assert e.value.status == 403 and e.value.type == "forbidden"


def test_key_revocation_is_audited(client, console_headers, db):
    h = console_headers("u_dev", "developer")
    kid = client.post("/v1/keys", json={"name": "k"}, headers=h).json()["id"]
    assert client.delete(f"/v1/keys/{kid}", headers=h).status_code == 204
    row = db.query(AuditLog).filter_by(action="key.revoked").one()
    assert row.subject == kid and row.actor_id == "u_dev"


def test_api_error_extra_fields_reach_problem_body():
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/x")
    def x():
        raise ApiError(409, "promotion_blocked", "blocked", extra={"reasons": ["a", "b"]})

    body = TestClient(app).get("/x").json()
    assert body["status"] == 409 and body["title"] == "Promotion blocked"
    assert body["reasons"] == ["a", "b"]
```

In `apps/api/tests/test_cli.py` add `import pytest` and `from moderation_api.db.models import AuditLog, User` to the imports at the top, then append:

```python
def test_cli_set_role_creates_updates_and_audits(app, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["set-role", "--id", "u_x", "--email", "x@example.com", "--role", "reviewer", "--actor", "cli:t"])
    main(["set-role", "--id", "u_x", "--role", "admin", "--actor", "cli:t"])
    with app.state.session_factory() as db:
        assert db.get(User, "u_x").role == "admin"
        details = [a.detail for a in db.query(AuditLog).filter_by(subject="u_x")]
    assert sorted(details, key=lambda d: d["to"]) == [
        {"from": "reviewer", "to": "admin"},
        {"from": None, "to": "reviewer"},
    ]


def test_cli_set_role_unknown_user_needs_email(app, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    with pytest.raises(SystemExit):
        main(["set-role", "--id", "u_missing", "--role", "admin"])
```

- [x] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_roles.py tests/test_cli.py -q`
Expected: FAIL — `ImportError: cannot import name 'require_role'`, 404 on `/v1/me`, `invalid choice: 'set-role'`.

- [x] **Step 3: Errors**

In `apps/api/moderation_api/errors.py` add to `_TITLES`:

```python
    "forbidden": "Forbidden",
    "conflict": "Conflict",
    "promotion_blocked": "Promotion blocked",
```

Replace `ApiError.__init__` and the `_api_error` handler body:

```python
class ApiError(Exception):
    def __init__(
        self,
        status: int,
        type_: str,
        detail: str,
        headers: dict | None = None,
        extra: dict | None = None,
    ):
        self.status = status
        self.type = type_
        self.title = _TITLES.get(type_, type_)
        self.detail = detail
        self.headers = headers or {}
        self.extra = extra or {}
```

```python
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        resp = problem(request, exc.status, exc.type, exc.detail, **exc.extra)
        for k, v in exc.headers.items():
            resp.headers[k] = v
        return resp
```

- [x] **Step 4: Audit helper and roles**

`apps/api/moderation_api/services/audit.py`:

```python
from sqlalchemy.orm import Session

from moderation_api.db.models import AuditLog
from moderation_api.ids import new_id


def write_audit(
    db: Session, *, actor_id: str, action: str, subject: str, detail: dict | None = None
) -> None:
    """Stage an audit row in the caller's transaction; the caller commits (spec 09)."""
    db.add(
        AuditLog(
            id=new_id("aud"), actor_id=actor_id, action=action, subject=subject, detail=detail or {}
        )
    )
```

Append to `apps/api/moderation_api/auth_console.py`:

```python
# DECISION: roles are ranked; an admin can do everything a reviewer can.
ROLE_RANK = {"developer": 0, "reviewer": 1, "admin": 2}


def require_role(role: str):
    """Console dependency: the signed-in user must hold `role` or a higher one."""
    needed = ROLE_RANK[role]

    def _dependency(user: User = Depends(require_console_user)) -> User:
        if ROLE_RANK.get(user.role, 0) < needed:
            raise ApiError(403, "forbidden", f"requires the {role} role")
        return user

    return _dependency


require_reviewer = require_role("reviewer")
require_admin = require_role("admin")
```

- [x] **Step 5: `GET /v1/me`**

`apps/api/moderation_api/schemas/me.py`:

```python
from typing import Literal

from pydantic import BaseModel


class MeOut(BaseModel):
    id: str
    email: str
    role: Literal["developer", "reviewer", "admin"]
```

`apps/api/moderation_api/routers/me.py`:

```python
from fastapi import APIRouter, Depends

from moderation_api.auth_console import require_console_user
from moderation_api.db.models import User
from moderation_api.schemas.me import MeOut

router = APIRouter(prefix="/v1")


@router.get("/me", response_model=MeOut)
def me(user: User = Depends(require_console_user)) -> MeOut:
    return MeOut(id=user.id, email=user.email, role=user.role)
```

In `apps/api/moderation_api/main.py` change the router import to `from moderation_api.routers import feedback, health, keys, me, moderate, requests, usage` and add `app.include_router(me.router)` after `app.include_router(keys.router)`.

- [x] **Step 6: Audit key revocation**

In `apps/api/moderation_api/routers/keys.py` import `from moderation_api.services.audit import write_audit` and in `revoke()` replace the two lines `row.revoked_at = datetime.now(UTC)` / `db.commit()` with:

```python
    row.revoked_at = datetime.now(UTC)
    write_audit(db, actor_id=user.id, action="key.revoked", subject=row.id, detail={"prefix": row.prefix})
    db.commit()
```

- [x] **Step 7: `set-role` CLI**

In `apps/api/moderation_api/cli.py` add imports `import getpass`, `from moderation_api.auth_console import ROLE_RANK`, `from moderation_api.services.audit import write_audit`, and these functions above `main`:

```python
def _default_actor() -> str:
    try:
        return f"cli:{getpass.getuser()}"
    except (OSError, KeyError):  # no login name in some containers
        return "cli"


def set_role(args) -> None:
    with _session_factory()() as db:
        user = db.get(User, args.id)
        old = user.role if user else None
        if user is None:
            if not args.email:
                sys.exit(f"user {args.id} not found; pass --email to create it")
            user = User(id=args.id, email=args.email, role=args.role)
            db.add(user)
        else:
            user.role = args.role
        write_audit(
            db,
            actor_id=args.actor,
            action="user.role_changed",
            subject=args.id,
            detail={"from": old, "to": args.role},
        )
        db.commit()
    print(f"user {args.id} role {args.role}")
```

In `main()` before `args = p.parse_args(argv)` add:

```python
    r = sub.add_parser("set-role", help="grant a console role (audited)")
    r.add_argument("--id", required=True, help="Supabase auth user id")
    r.add_argument("--role", required=True, choices=sorted(ROLE_RANK))
    r.add_argument("--email", help="needed only when the user has never signed in")
    r.add_argument("--actor", default=_default_actor())
    r.set_defaults(fn=set_role)
```

- [x] **Step 8: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_roles.py tests/test_cli.py tests/test_keys.py -q`
Expected: PASS.

- [x] **Step 9: Spec 02**

In `docs/spec/02-api-contract.md`, add to the error table (before the 413 row):

```markdown
| 403 | `forbidden` | console user lacks the role the endpoint needs (`reviewer` or `admin`) <!-- added during Phase 3 --> |
| 409 | `conflict` | review item already decided <!-- added during Phase 3 --> |
| 409 | `promotion_blocked` | model promotion rule not met; body has `reasons: [string]` <!-- added during Phase 3 --> |
```

Under "Key management" add:

```markdown
- `GET /v1/me` → `{ "id", "email", "role": "developer | reviewer | admin" }` (console session; used by the console to show role pages) <!-- added during Phase 3 -->
- Key revocation is written to the audit log (`key.revoked`). <!-- added during Phase 3 -->
```

- [x] **Step 10: Commit**

```bash
git add apps/api/moderation_api/services/audit.py apps/api/moderation_api/routers/me.py apps/api/moderation_api/schemas/me.py apps/api/moderation_api/errors.py apps/api/moderation_api/auth_console.py apps/api/moderation_api/routers/keys.py apps/api/moderation_api/main.py apps/api/moderation_api/cli.py apps/api/tests/conftest.py apps/api/tests/test_roles.py apps/api/tests/test_cli.py docs/spec/02-api-contract.md
git commit -m "feat(api): roles, GET /v1/me, audit log helper, audited key revocation and set-role"
```

### Task 3: Second-review selection and Cohen's κ

**Files:**
- Create: `apps/api/moderation_api/services/agreement.py`, `apps/api/tests/test_agreement.py`

**Interfaces:**
- Produces: `SECOND_REVIEW_EVERY = 10`; `selected_for_second_review(item_id: str) -> bool`; `cohen_kappa(a: list[str], b: list[str]) -> float | None` (None when empty; raises `ValueError` on length mismatch).

- [x] **Step 1: Write the failing test**

`apps/api/tests/test_agreement.py`:

```python
import pytest

from moderation_api.ids import new_id
from moderation_api.services.agreement import cohen_kappa, selected_for_second_review


def test_kappa_textbook_example():
    # po = 0.75, pe = 0.5*0.25 + 0.5*0.75 = 0.5 -> kappa = 0.5
    assert cohen_kappa(["h", "h", "n", "n"], ["h", "n", "n", "n"]) == pytest.approx(0.5)


def test_kappa_edges():
    assert cohen_kappa([], []) is None
    assert cohen_kappa(["hate", "hate"], ["hate", "hate"]) == 1.0
    assert cohen_kappa(["hate"], ["neutral"]) == 0.0
    with pytest.raises(ValueError):
        cohen_kappa(["a"], [])


def test_second_review_selection_is_deterministic_and_about_one_in_ten():
    ids = [new_id("rev") for _ in range(5000)]
    picked = [selected_for_second_review(i) for i in ids]
    assert picked == [selected_for_second_review(i) for i in ids]
    assert 0.08 < sum(picked) / len(ids) < 0.12
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_agreement.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'moderation_api.services.agreement'`.

- [x] **Step 3: Implement**

`apps/api/moderation_api/services/agreement.py`:

```python
"""Reviewer agreement (spec 09): which items get a second review, and Cohen's kappa."""

import hashlib
from collections import Counter

SECOND_REVIEW_EVERY = 10


def selected_for_second_review(item_id: str) -> bool:
    # DECISION: "every 10th item" = sha256(id) mod 10 == 0: about 1 in 10, reproducible, and
    # independent of the order in which reviewers happen to work.
    return int(hashlib.sha256(item_id.encode()).hexdigest()[-8:], 16) % SECOND_REVIEW_EVERY == 0


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa between two raters' labels on the same items; None without items."""
    if len(a) != len(b):
        raise ValueError("label lists differ in length")
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_agreement.py -q`
Expected: PASS.

- [x] **Step 5: Commit**

```bash
git add apps/api/moderation_api/services/agreement.py apps/api/tests/test_agreement.py
git commit -m "feat(api): second-review selection and Cohen's kappa"
```

### Task 4: Review endpoints

**Files:**
- Create: `apps/api/moderation_api/schemas/review.py`, `apps/api/moderation_api/services/review.py`, `apps/api/moderation_api/routers/review.py`, `apps/api/tests/test_review_api.py`
- Modify: `apps/api/moderation_api/main.py`, `docs/spec/02-api-contract.md`, `docs/spec/09-review-governance.md`

**Interfaces:**
- Consumes: `write_audit` (Task 2), `require_reviewer` (Task 2), `selected_for_second_review`, `cohen_kappa` (Task 3), `ReviewItem.needs_second_review` (Task 1).
- Produces: `DECIDED = ("agreed", "overturned")`, `RETRAIN_THRESHOLD = 300`; `awaiting_second(user_id: str | None = None)` (SQL condition); `queue(db, user, limit) -> list[ReviewItem]`; `item_out(db, item) -> ReviewItemOut`; `decide(db, item_id, user, action, label=None, target_groups=None, note=None) -> tuple[ReviewItem, str]` (stage `"first"|"second"`); `stats(db) -> ReviewStats`. HTTP: `GET /v1/review/queue?limit=1..50` → `{"items": [ReviewItemOut]}`; `POST /v1/review/{id}/decision` `{action, label?, target_groups?, note?}` → `ReviewDecisionOut`; `GET /v1/review/stats` → `ReviewStats`. Field names are listed in the schema file below; the console (Task 13) uses them verbatim.

- [x] **Step 1: Write the failing tests**

`apps/api/tests/test_review_api.py`:

```python
from datetime import UTC, datetime

from moderation_api.db.models import ApiKey, AuditLog, ModelVersion
from tests.helpers_governance import flag


def _queue(client, headers):
    r = client.get("/v1/review/queue", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["items"]


def _decide(client, headers, item_id, **body):
    return client.post(f"/v1/review/{item_id}/decision", json=body, headers=headers)


def test_developer_cannot_open_queue(client, console_headers):
    r = client.get("/v1/review/queue", headers=console_headers("u_dev", "developer"))
    assert r.status_code == 403 and r.json()["type"].endswith("/forbidden")


def test_queue_shows_flagged_item(client, auth, console_headers):
    rid = flag(client, auth)
    items = _queue(client, console_headers())
    assert len(items) == 1
    it = items[0]
    assert it["request_id"] == rid and it["reason"] == "severe" and it["stage"] == "first"
    assert it["input_text"] == "you stubhate them" and it["decision"]["label"] == "hate"
    assert it["model_version"] == "text-stub-0.0.1" and it["feedback"] is None
    assert it["explanation"]["spans"][0]["text"] == "stubhate"


def test_queue_limit_is_validated(client, console_headers):
    assert client.get("/v1/review/queue?limit=0", headers=console_headers()).status_code == 400


def test_agree_records_decision_and_audit(client, auth, console_headers, db):
    flag(client, auth)
    h = console_headers()
    item = _queue(client, h)[0]
    r = _decide(client, h, item["id"], action="agree")
    assert r.status_code == 200
    assert r.json()["status"] == "agreed" and r.json()["stage"] == "first"
    assert r.json()["final_label"] == "hate" and r.json()["final_target_groups"] == ["other"]
    assert _queue(client, h) == []
    row = db.query(AuditLog).filter_by(action="review.decided").one()
    assert row.subject == item["id"] and row.actor_id == "u_reviewer"
    assert row.detail == {"stage": "first", "action": "agree", "label": "hate", "target_groups": ["other"]}


def test_overturn_needs_label(client, auth, console_headers):
    flag(client, auth)
    h = console_headers()
    item = _queue(client, h)[0]
    assert _decide(client, h, item["id"], action="overturn").status_code == 400


def test_overturn_targets_only_for_hate(client, auth, console_headers):
    flag(client, auth, "stubhate one")
    flag(client, auth, "stubhate two")
    h = console_headers()
    a, b = _queue(client, h)
    r1 = _decide(client, h, a["id"], action="overturn", label="neutral", target_groups=["religion"])
    assert r1.json()["status"] == "overturned" and r1.json()["final_target_groups"] == []
    r2 = _decide(client, h, b["id"], action="overturn", label="hate", target_groups=["religion"])
    assert r2.json()["final_label"] == "hate" and r2.json()["final_target_groups"] == ["religion"]


def test_skip_and_unknown_item(client, auth, console_headers):
    flag(client, auth)
    h = console_headers()
    item = _queue(client, h)[0]
    assert _decide(client, h, item["id"], action="skip").json()["status"] == "skipped"
    assert _queue(client, h) == []
    assert _decide(client, h, "rev_nope", action="agree").status_code == 404


def test_second_review_is_blind_and_measured(client, auth, console_headers, monkeypatch):
    monkeypatch.setattr(
        "moderation_api.services.review.selected_for_second_review", lambda _id: True
    )
    flag(client, auth)
    a, b = console_headers("u_a"), console_headers("u_b")
    item = _queue(client, a)[0]
    assert _decide(client, a, item["id"], action="agree").status_code == 200
    assert _queue(client, a) == []  # the first reviewer never second-reviews their own item
    second = _queue(client, b)
    assert [s["id"] for s in second] == [item["id"]] and second[0]["stage"] == "second"
    r = _decide(client, b, item["id"], action="overturn", label="offensive")
    assert r.json()["stage"] == "second"
    assert r.json()["second_label"] == "offensive" and r.json()["final_label"] == "hate"
    assert _decide(client, console_headers("u_c"), item["id"], action="agree").status_code == 409
    s = client.get("/v1/review/stats", headers=a).json()
    assert s["kappa_n"] == 1 and s["kappa"] == 0.0 and s["awaiting_second"] == 0


def test_feedback_item_shows_the_developers_correction(client, auth, console_headers):
    rid = client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth).json()["request_id"]
    client.post(
        "/v1/feedback",
        json={"request_id": rid, "correct_label": "offensive", "note": "slur in context"},
        headers=auth,
    )
    it = _queue(client, console_headers())[0]
    assert it["reason"] == "feedback"
    assert it["feedback"] == {
        "correct_label": "offensive",
        "correct_target_groups": None,
        "note": "slur in context",
    }


def test_stats_and_retrain_counter(client, auth, console_headers, db):
    for i in range(3):
        flag(client, auth, f"stubhate {i}")
    h = console_headers()
    x, y, z = _queue(client, h)
    _decide(client, h, x["id"], action="agree")
    _decide(client, h, y["id"], action="overturn", label="neutral")
    _decide(client, h, z["id"], action="skip")
    s = client.get("/v1/review/stats", headers=h).json()
    assert (s["pending"], s["agreed"], s["overturned"], s["skipped"]) == (0, 1, 1, 1)
    assert s["reviewed_since_last_model"] == 2 and s["retrain_threshold"] == 300
    db.add(
        ModelVersion(
            id="mv_old",
            detector="text",
            version="text-old",
            artifact_uri="x",
            created_at=datetime(2000, 1, 1, tzinfo=UTC),
        )
    )
    db.commit()
    assert client.get("/v1/review/stats", headers=h).json()["reviewed_since_last_model"] == 2
    db.add(
        ModelVersion(
            id="mv_new",
            detector="text",
            version="text-new",
            artifact_uri="x",
            created_at=datetime(2999, 1, 1, tzinfo=UTC),
        )
    )
    db.commit()
    assert client.get("/v1/review/stats", headers=h).json()["reviewed_since_last_model"] == 0


def test_queue_hides_text_of_keys_without_stored_inputs(client, auth, console_headers, db):
    db.get(ApiKey, "key_test").store_inputs = False
    db.commit()
    flag(client, auth)
    assert _queue(client, console_headers())[0]["input_text"] is None
```

- [x] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_review_api.py -q`
Expected: FAIL — 404 on `/v1/review/queue` and `ModuleNotFoundError: moderation_api.services.review` for the monkeypatch test.

- [x] **Step 3: Schemas**

`apps/api/moderation_api/schemas/review.py`:

```python
from typing import Literal

from pydantic import BaseModel, Field

from moderation_api.detectors.base import Label, TargetGroup
from moderation_api.schemas.common import Decision, ExplanationOut


class FeedbackOut(BaseModel):
    correct_label: Label
    correct_target_groups: list[TargetGroup] | None
    note: str | None


class ReviewItemOut(BaseModel):
    id: str
    request_id: str
    reason: str
    status: str
    stage: Literal["first", "second"]
    created_at: str | None
    endpoint: str
    model_version: str
    language_detected: str
    input_text: str | None
    decision: Decision
    explanation: ExplanationOut
    feedback: FeedbackOut | None


class ReviewQueue(BaseModel):
    items: list[ReviewItemOut]


class ReviewDecisionIn(BaseModel):
    action: Literal["agree", "overturn", "skip"]
    label: Label | None = None
    target_groups: list[TargetGroup] = []
    note: str | None = Field(default=None, max_length=500)


class ReviewDecisionOut(BaseModel):
    id: str
    status: str
    stage: Literal["first", "second"]
    final_label: Label | None
    final_target_groups: list[TargetGroup] | None
    second_label: Label | None


class ReviewStats(BaseModel):
    pending: int
    awaiting_second: int
    agreed: int
    overturned: int
    skipped: int
    reviewed_since_last_model: int
    retrain_threshold: int
    kappa: float | None
    kappa_n: int
```

- [x] **Step 4: Service**

`apps/api/moderation_api/services/review.py`:

```python
"""Human review queue (spec 09): first decisions, blind second reviews, agreement, counters."""

from datetime import UTC, datetime

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from moderation_api.db.models import Feedback, ModelVersion, RequestRecord, ReviewItem, User
from moderation_api.errors import ApiError
from moderation_api.schemas.common import Decision, ExplanationOut
from moderation_api.schemas.review import FeedbackOut, ReviewItemOut, ReviewStats
from moderation_api.services.agreement import cohen_kappa, selected_for_second_review
from moderation_api.services.audit import write_audit

DECIDED = ("agreed", "overturned")
RETRAIN_THRESHOLD = 300


def _iso(dt: datetime | None) -> str | None:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


def awaiting_second(user_id: str | None = None):
    """Decided items picked for a second review that nobody has second-reviewed yet."""
    cond = [
        ReviewItem.needs_second_review.is_(True),
        ReviewItem.second_label.is_(None),
        ReviewItem.status.in_(DECIDED),
    ]
    if user_id is not None:
        cond.append(ReviewItem.reviewer_id != user_id)
    return and_(*cond)


def queue(db: Session, user: User, limit: int) -> list[ReviewItem]:
    """Second reviews first (they finish the agreement sample), then pending items, oldest first."""
    second = list(
        db.scalars(
            select(ReviewItem)
            .where(awaiting_second(user.id))
            .order_by(ReviewItem.reviewed_at, ReviewItem.id)
            .limit(limit)
        )
    )
    if len(second) >= limit:
        return second
    first = db.scalars(
        select(ReviewItem)
        .where(ReviewItem.status == "pending")
        .order_by(ReviewItem.created_at, ReviewItem.id)
        .limit(limit - len(second))
    )
    return [*second, *first]


def item_out(db: Session, item: ReviewItem) -> ReviewItemOut:
    req = db.get(RequestRecord, item.request_id)
    fb = db.scalars(
        select(Feedback)
        .where(Feedback.request_id == req.id)
        .order_by(Feedback.created_at.desc(), Feedback.id.desc())
    ).first()
    return ReviewItemOut(
        id=item.id,
        request_id=req.id,
        reason=item.reason,
        status=item.status,
        stage="first" if item.status == "pending" else "second",
        created_at=_iso(item.created_at),
        endpoint=req.endpoint,
        model_version=req.model_version,
        language_detected=req.language_detected,
        input_text=req.input_text,
        decision=Decision(
            label=req.label,
            scores=req.scores,
            confidence=req.confidence,
            target_groups=req.target_groups,
            policy_category=req.policy_category,
            severity=req.severity,
            recommended_action=req.recommended_action,
            needs_review=req.needs_review,
        ),
        explanation=ExplanationOut(**req.explanation),
        feedback=FeedbackOut(
            correct_label=fb.correct_label,
            correct_target_groups=fb.correct_target_groups,
            note=fb.note,
        )
        if fb
        else None,
    )


def decide(
    db: Session,
    item_id: str,
    user: User,
    action: str,
    label: str | None = None,
    target_groups: list[str] | None = None,
    note: str | None = None,
) -> tuple[ReviewItem, str]:
    item = db.get(ReviewItem, item_id)
    if item is None:
        raise ApiError(404, "not_found", "review item not found")
    if action == "overturn" and label is None:
        raise ApiError(400, "validation_error", "overturn needs a label")
    req = db.get(RequestRecord, item.request_id)
    chosen = label if action == "overturn" else req.label
    # DECISION: target groups only accompany hate (spec 02, changed in Phase 2).
    if chosen != "hate":
        targets: list[str] = []
    elif action == "overturn":
        targets = list(target_groups or [])
    else:
        targets = list(req.target_groups)
    if item.status == "pending":
        stage = "first"
        item.reviewer_id, item.reviewer_note, item.reviewed_at = user.id, note, datetime.now(UTC)
        if action == "skip":
            item.status = "skipped"
        else:
            item.status = "agreed" if action == "agree" else "overturned"
            item.final_label, item.final_target_groups = chosen, targets
            item.needs_second_review = selected_for_second_review(item.id)
    elif (
        item.needs_second_review
        and item.second_label is None
        and item.status in DECIDED
        and item.reviewer_id != user.id
    ):
        stage = "second"
        if action == "skip":
            # DECISION: a skipped second review leaves the agreement sample.
            item.needs_second_review = False
        else:
            item.second_label, item.second_reviewer_id = chosen, user.id
    else:
        raise ApiError(409, "conflict", "this item has already been reviewed")
    write_audit(
        db,
        actor_id=user.id,
        action="review.decided",
        subject=item.id,
        detail={
            "stage": stage,
            "action": action,
            "label": None if action == "skip" else chosen,
            "target_groups": [] if action == "skip" else targets,
        },
    )
    db.commit()
    return item, stage


def stats(db: Session) -> ReviewStats:
    counts = dict(
        db.execute(select(ReviewItem.status, func.count()).group_by(ReviewItem.status)).all()
    )
    awaiting = db.scalar(select(func.count()).select_from(ReviewItem).where(awaiting_second()))
    pairs = db.execute(
        select(ReviewItem.final_label, ReviewItem.second_label).where(
            ReviewItem.second_label.is_not(None), ReviewItem.final_label.is_not(None)
        )
    ).all()
    kappa = cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])
    # DECISION: "new reviewed items" = exportable text items reviewed after the newest
    # registered text model (spec 09 trigger for retraining).
    last_model = db.scalar(
        select(func.max(ModelVersion.created_at)).where(ModelVersion.detector == "text")
    )
    q = (
        select(func.count())
        .select_from(ReviewItem)
        .join(RequestRecord, RequestRecord.id == ReviewItem.request_id)
        .where(
            ReviewItem.status.in_(DECIDED),
            RequestRecord.endpoint == "text",
            RequestRecord.input_text.is_not(None),
        )
    )
    if last_model is not None:
        q = q.where(ReviewItem.reviewed_at > last_model)
    return ReviewStats(
        pending=counts.get("pending", 0),
        awaiting_second=awaiting or 0,
        agreed=counts.get("agreed", 0),
        overturned=counts.get("overturned", 0),
        skipped=counts.get("skipped", 0),
        reviewed_since_last_model=db.scalar(q) or 0,
        retrain_threshold=RETRAIN_THRESHOLD,
        kappa=None if kappa is None else round(kappa, 4),
        kappa_n=len(pairs),
    )
```

- [x] **Step 5: Router**

`apps/api/moderation_api/routers/review.py`:

```python
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from moderation_api.auth_console import require_reviewer
from moderation_api.db.models import User
from moderation_api.db.session import get_db
from moderation_api.schemas.review import (
    ReviewDecisionIn,
    ReviewDecisionOut,
    ReviewQueue,
    ReviewStats,
)
from moderation_api.services import review

router = APIRouter(prefix="/v1/review")


@router.get("/queue", response_model=ReviewQueue)
def get_queue(
    limit: int = Query(default=20, ge=1, le=50),
    user: User = Depends(require_reviewer),
    db: Session = Depends(get_db),
) -> ReviewQueue:
    return ReviewQueue(items=[review.item_out(db, it) for it in review.queue(db, user, limit)])


@router.post("/{item_id}/decision", response_model=ReviewDecisionOut)
def post_decision(
    item_id: str,
    body: ReviewDecisionIn,
    user: User = Depends(require_reviewer),
    db: Session = Depends(get_db),
) -> ReviewDecisionOut:
    item, stage = review.decide(
        db, item_id, user, body.action, body.label, body.target_groups, body.note
    )
    return ReviewDecisionOut(
        id=item.id,
        status=item.status,
        stage=stage,
        final_label=item.final_label,
        final_target_groups=item.final_target_groups,
        second_label=item.second_label,
    )


@router.get("/stats", response_model=ReviewStats)
def get_stats(
    _user: User = Depends(require_reviewer), db: Session = Depends(get_db)
) -> ReviewStats:
    return review.stats(db)
```

In `apps/api/moderation_api/main.py` change the router import to `from moderation_api.routers import feedback, health, keys, me, moderate, requests, review, usage` and add `app.include_router(review.router)` after `app.include_router(me.router)`.

- [x] **Step 6: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_review_api.py tests/test_feedback.py -q`
Expected: PASS. Then `make test` and `make lint` — PASS.

- [x] **Step 7: Spec 02 and 09**

In `docs/spec/02-api-contract.md` add after the "Key management" section:

```markdown
## Review (console-only, role `reviewer` or `admin`)

<!-- added during Phase 3 -->

- `GET /v1/review/queue?limit=20` (1–50) → `{ "items": [ReviewItem] }`. Items awaiting a second review by someone other than their first reviewer come first, then `pending` items, oldest first.
  `ReviewItem`: `{ "id", "request_id", "reason", "status", "stage": "first | second", "created_at", "endpoint", "model_version", "language_detected", "input_text": string | null, "decision": Decision, "explanation": Explanation, "feedback": { "correct_label", "correct_target_groups", "note" } | null }`. `input_text` is null when the key does not store inputs or the input was deleted or purged.
- `POST /v1/review/{id}/decision` `{ "action": "agree | overturn | skip", "label": "<label, required for overturn>", "target_groups": [], "note": "≤ 500 chars" }` → `200 { "id", "status", "stage", "final_label", "final_target_groups", "second_label" }`. `404 not_found`; `409 conflict` when the item is already decided and not awaiting this user's second review; `400 validation_error` for overturn without a label. Target groups are kept only when the final label is `hate`.
- `GET /v1/review/stats` → `{ "pending", "awaiting_second", "agreed", "overturned", "skipped", "reviewed_since_last_model", "retrain_threshold": 300, "kappa": number | null, "kappa_n" }`.
```

In `docs/spec/09-review-governance.md`, under "Review queue", add:

```markdown
<!-- added during Phase 3 -->
- Second review: when the first decision is made, the item is selected for a second review if `sha256(item id) mod 10 = 0` (about every 10th item, reproducible) and `needs_second_review` is set. It then appears first in the queue of every *other* reviewer; the second reviewer sees the input and the model decision but not the first reviewer's decision. Their label goes to `second_label`; κ is Cohen's kappa between `final_label` and `second_label` over all items that have both. A skipped second review drops the item from the sample.
- Skip on a first review sets `status = skipped`; the item leaves the queue.
- Roles are ranked `admin` ⊃ `reviewer` ⊃ `developer`; `python -m moderation_api.cli set-role --id <uid> --role reviewer` grants a role.
- Retrain counter ("new reviewed items"): `agreed`/`overturned` text items whose input is stored, reviewed after the newest `text` row in `model_versions`.
```

- [x] **Step 8: Commit**

```bash
git add apps/api/moderation_api/schemas/review.py apps/api/moderation_api/services/review.py apps/api/moderation_api/routers/review.py apps/api/moderation_api/main.py apps/api/tests/test_review_api.py docs/spec/02-api-contract.md docs/spec/09-review-governance.md
git commit -m "feat(api): review queue, decisions with blind second review, stats with kappa"
```

### Task 5: Deletion, redaction and the retention purge

**Files:**
- Create: `apps/api/moderation_api/services/retention.py`, `apps/api/tests/test_retention.py`, `.github/workflows/purge-inputs.yml`
- Modify: `apps/api/moderation_api/routers/requests.py`, `apps/api/moderation_api/services/logging.py`, `apps/api/moderation_api/services/explanations.py`, `apps/api/moderation_api/cli.py`, `apps/api/tests/test_cli.py`, `docs/spec/02-api-contract.md`, `docs/spec/13-privacy-security.md`

**Interfaces:**
- Consumes: `write_audit` (Task 2), `DECIDED` (Task 4), `make_request` (Task 1).
- Produces: `DELETED_EXPLANATION: dict`; `redact_explanation(expl: dict) -> dict`; `purge_inputs(db, *, now: datetime, retention_days: int, actor_id: str = "system:purge") -> int`; `DELETE /v1/requests/{id}` → 204; CLI `purge-inputs [--days N]`.

- [x] **Step 1: Write the failing tests**

`apps/api/tests/test_retention.py`:

```python
from datetime import UTC, datetime, timedelta

from moderation_api.db.models import ApiKey, AuditLog, RequestRecord, ReviewItem
from moderation_api.detectors.base import DetectorInput, DetectorOutput, Explanation
from moderation_api.services.explanations import complete_explanation
from moderation_api.services.retention import purge_inputs, redact_explanation
from tests.helpers_governance import make_request

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
OLD = NOW - timedelta(days=40)


def test_delete_removes_inputs_and_is_audited(client, auth, db):
    r = client.post(
        "/v1/moderate/text",
        json={"text": "you stubhate them", "context": {"content_id": "c1"}},
        headers=auth,
    )
    rid = r.json()["request_id"]
    assert client.delete(f"/v1/requests/{rid}", headers=auth).status_code == 204
    db.expire_all()
    row = db.get(RequestRecord, rid)
    assert row.input_text is None and row.context is None and row.input_blob_uri is None
    assert row.explanation == {"method": "deleted", "spans": [], "regions": [], "normalized_text": None}
    assert row.label == "hate" and row.input_hash  # the decision and hash stay
    audit = db.query(AuditLog).filter_by(action="request.inputs_deleted").one()
    assert audit.subject == rid and audit.actor_id == "key:key_test"
    expl = client.get(f"/v1/requests/{rid}/explanation", headers=auth).json()
    assert expl["explanation"]["method"] == "deleted"


def test_delete_other_keys_request_is_404(client, auth, db):
    assert client.delete("/v1/requests/req_nope", headers=auth).status_code == 404


def test_store_inputs_false_keeps_no_text_in_explanation(client, auth, db):
    db.get(ApiKey, "key_test").store_inputs = False
    db.commit()
    rid = client.post(
        "/v1/moderate/text", json={"text": "you stubhate them"}, headers=auth
    ).json()["request_id"]
    db.expire_all()
    row = db.get(RequestRecord, rid)
    assert row.input_text is None and row.explanation["normalized_text"] is None
    assert row.explanation["spans"][0] == {"start": 4, "end": 12, "text": "", "weight": 1.0}


def test_redact_explanation():
    e = {"method": "occlusion", "spans": [{"start": 0, "end": 2, "text": "hi", "weight": 0.5}],
         "regions": [], "normalized_text": "hi"}
    assert redact_explanation(e) == {
        "method": "occlusion",
        "spans": [{"start": 0, "end": 2, "text": "", "weight": 0.5}],
        "regions": [],
        "normalized_text": None,
    }


def test_deferred_explanation_never_overwrites_a_deletion(app, db, api_key):
    row = make_request("req_d")
    row.explanation = {"method": "deleted", "spans": [], "regions": [], "normalized_text": None}
    db.add(row)
    db.commit()
    out = DetectorOutput(
        label="hate",
        scores={"hate": 0.9, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1},
        explanation=Explanation(method="occlusion", normalized_text="secret text"),
        model_version="text-stub-0.0.1",
    )
    complete_explanation(app, "req_d", DetectorInput(text="secret text"), out)
    db.expire_all()
    assert db.get(RequestRecord, "req_d").explanation["method"] == "deleted"


def test_purge_keeps_open_and_recently_reviewed_items(db, api_key):
    db.add_all(
        [
            make_request("req_old", created_at=OLD),
            make_request("req_pending", created_at=OLD),
            make_request("req_reviewed_long_ago", created_at=OLD),
            make_request("req_reviewed_recently", created_at=OLD),
            make_request("req_second_due", created_at=OLD),
            make_request("req_new", created_at=NOW - timedelta(days=1)),
        ]
    )
    db.add_all(
        [
            ReviewItem(id="rev_p", request_id="req_pending", reason="severe"),
            ReviewItem(
                id="rev_l",
                request_id="req_reviewed_long_ago",
                reason="severe",
                status="agreed",
                final_label="hate",
                reviewed_at=NOW - timedelta(days=35),
            ),
            ReviewItem(
                id="rev_r",
                request_id="req_reviewed_recently",
                reason="severe",
                status="agreed",
                final_label="hate",
                reviewed_at=NOW - timedelta(days=5),
            ),
            ReviewItem(
                id="rev_s",
                request_id="req_second_due",
                reason="severe",
                status="agreed",
                final_label="hate",
                reviewed_at=NOW - timedelta(days=35),
                needs_second_review=True,
            ),
        ]
    )
    db.commit()
    assert purge_inputs(db, now=NOW, retention_days=30) == 2
    db.expire_all()
    purged = {r.id for r in db.query(RequestRecord).filter(RequestRecord.input_text.is_(None))}
    assert purged == {"req_old", "req_reviewed_long_ago"}
    assert db.get(RequestRecord, "req_old").explanation["method"] == "deleted"
    audit = db.query(AuditLog).filter_by(action="inputs.purged").one()
    assert audit.detail["count"] == 2 and audit.detail["retention_days"] == 30
```

Append to `apps/api/tests/test_cli.py`:

```python
def test_cli_purge_inputs(app, capsys, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["purge-inputs", "--days", "30"])
    assert "purged inputs of 0 requests" in capsys.readouterr().out
```

- [x] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_retention.py tests/test_cli.py -q`
Expected: FAIL — `ModuleNotFoundError: moderation_api.services.retention`, 405 on `DELETE /v1/requests/{id}`.

- [x] **Step 3: Retention service**

`apps/api/moderation_api/services/retention.py`:

```python
"""Stored-input lifecycle (spec 13): redaction, deletion on request, and the daily purge."""

from datetime import datetime, timedelta

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session

from moderation_api.db.models import RequestRecord, ReviewItem
from moderation_api.services.audit import write_audit
from moderation_api.services.review import DECIDED

# The explanation holds normalized_text and span texts, i.e. copies of the input.
DELETED_EXPLANATION = {"method": "deleted", "spans": [], "regions": [], "normalized_text": None}


def redact_explanation(expl: dict) -> dict:
    """Keep the method and offsets, drop every copy of the input text."""
    return {
        **expl,
        "normalized_text": None,
        "spans": [{**s, "text": ""} for s in expl.get("spans", [])],
    }


def scrub_request(row: RequestRecord) -> None:
    row.input_text = None
    row.input_blob_uri = None
    row.context = None
    row.explanation = dict(DELETED_EXPLANATION)


def purge_inputs(
    db: Session, *, now: datetime, retention_days: int, actor_id: str = "system:purge"
) -> int:
    """Null inputs older than the retention window, except where a reviewer still needs them."""
    cutoff = now - timedelta(days=retention_days)
    # DECISION: "review items keep their text until reviewed, then follow the same rule" =
    # keep while pending or awaiting a second review, then for retention_days after review.
    still_open = or_(
        ReviewItem.status == "pending",
        and_(
            ReviewItem.needs_second_review.is_(True),
            ReviewItem.second_label.is_(None),
            ReviewItem.status.in_(DECIDED),
        ),
    )
    keep = select(ReviewItem.request_id).where(or_(still_open, ReviewItem.reviewed_at >= cutoff))
    result = db.execute(
        update(RequestRecord)
        .where(
            RequestRecord.created_at < cutoff,
            or_(RequestRecord.input_text.is_not(None), RequestRecord.input_blob_uri.is_not(None)),
            RequestRecord.id.not_in(keep),
        )
        .values(input_text=None, input_blob_uri=None, explanation=dict(DELETED_EXPLANATION))
        .execution_options(synchronize_session=False)
    )
    count = result.rowcount or 0
    write_audit(
        db,
        actor_id=actor_id,
        action="inputs.purged",
        subject="requests",
        detail={"count": count, "retention_days": retention_days, "cutoff": cutoff.isoformat()},
    )
    db.commit()
    return count
```

- [x] **Step 4: Redact at write time and protect deletions**

In `apps/api/moderation_api/services/logging.py` import `from moderation_api.services.retention import redact_explanation` and in `record_request` replace `explanation=out.explanation.model_dump(),` with `explanation=explanation,`, computing it before `db.add(`:

```python
    explanation = out.explanation.model_dump()
    if not key.store_inputs:
        # spec 13: with store_inputs off no copy of the text is persisted, including spans.
        explanation = redact_explanation(explanation)
```

In `apps/api/moderation_api/services/explanations.py` import `from moderation_api.services.retention import redact_explanation` and replace the final block with:

```python
    with app.state.session_factory() as db:
        row = db.get(RequestRecord, request_id)
        # Only fill a pending explanation: never resurrect text after DELETE or a purge.
        if row is not None and row.explanation.get("method") == "pending":
            data = expl.model_dump()
            row.explanation = data if row.api_key.store_inputs else redact_explanation(data)
            db.commit()
```

- [x] **Step 5: `DELETE /v1/requests/{id}`**

In `apps/api/moderation_api/routers/requests.py` add imports `from fastapi import Response`, `from moderation_api.services.audit import write_audit`, `from moderation_api.services.retention import scrub_request` and the route:

```python
# DECISION: deletion uses the key but not the rate limit (like explanation polling). It keeps
# the decision, scores and input_hash (spec 13: the hash is kept indefinitely) and clears the
# text, blob, client context and explanation. A pending review item stays; the reviewer sees
# "input not stored".
@router.delete("/{request_id}", status_code=204)
def delete_inputs(
    request_id: str,
    key: ApiKeyContext = Depends(require_api_key),
    db: Session = Depends(get_db),
) -> Response:
    row = db.get(RequestRecord, request_id)
    if row is None or row.api_key_id != key.id:
        raise ApiError(404, "not_found", "request_id not found for this key")
    scrub_request(row)
    write_audit(db, actor_id=f"key:{key.id}", action="request.inputs_deleted", subject=row.id)
    db.commit()
    return Response(status_code=204)
```

- [x] **Step 6: `purge-inputs` CLI and the schedule**

In `apps/api/moderation_api/cli.py` add `from datetime import UTC, datetime` and `from moderation_api.services.retention import purge_inputs`, plus:

```python
def purge(args) -> None:
    days = args.days if args.days is not None else get_settings().input_retention_days
    with _session_factory()() as db:
        n = purge_inputs(db, now=datetime.now(UTC), retention_days=days)
    print(f"purged inputs of {n} requests older than {days} days")
```

and in `main()`:

```python
    g = sub.add_parser("purge-inputs", help="null stored inputs past INPUT_RETENTION_DAYS")
    g.add_argument("--days", type=int, default=None)
    g.set_defaults(fn=purge)
```

`.github/workflows/purge-inputs.yml`:

```yaml
name: purge-inputs
# Daily retention job (spec 13): nulls stored inputs older than INPUT_RETENTION_DAYS (30).
on:
  schedule:
    - cron: "17 3 * * *"
  workflow_dispatch:
concurrency: { group: purge-inputs, cancel-in-progress: false }
jobs:
  purge:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install ./apps/api
      - name: purge
        env:
          DATABASE_URL: ${{ secrets.DATABASE_URL }}
        run: |
          test -n "$DATABASE_URL" || { echo "set repository secret DATABASE_URL (Supabase pooler URI)"; exit 1; }
          cd apps/api && python -m moderation_api.cli purge-inputs
```

- [x] **Step 7: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_retention.py tests/test_cli.py tests/test_deferred_explanations.py tests/test_logging.py -q`
Expected: PASS. Then `make test` — PASS.

- [x] **Step 8: Spec 02 and 13**

In `docs/spec/02-api-contract.md`:
- In the `Explanation` method list add: "`deleted` (the stored inputs were deleted or purged; offsets and texts are gone) <!-- added during Phase 3 -->".
- After `GET /v1/requests/{request_id}/explanation` add:

```markdown
## DELETE /v1/requests/{request_id}

<!-- added during Phase 3 -->

Removes the stored inputs of one of the calling key's requests: `input_text`, `input_blob_uri`, `context` and the stored explanation (which contains the normalised text). The decision, scores and `input_hash` are kept. Authenticated with the API key; not counted against the rate limit. Response `204`. `404 not_found` if the request does not exist or belongs to another key. Recorded in the audit log.
```

In `docs/spec/13-privacy-security.md`, under "Data handling in the API" add:

```markdown
<!-- added during Phase 3 -->
- With `store_inputs = false` the stored explanation is redacted too (`normalized_text` null, span `text` empty; offsets kept).
- The purge keeps inputs of review items that are pending or awaiting a second review, and of items reviewed within the last `INPUT_RETENTION_DAYS`; it also replaces the stored explanation with `{"method": "deleted"}`. It runs daily from `.github/workflows/purge-inputs.yml` (repository secret `DATABASE_URL`) and writes one `inputs.purged` audit row per run.
```

- [x] **Step 9: Commit**

```bash
git add apps/api/moderation_api/services/retention.py apps/api/moderation_api/routers/requests.py apps/api/moderation_api/services/logging.py apps/api/moderation_api/services/explanations.py apps/api/moderation_api/cli.py apps/api/tests/test_retention.py apps/api/tests/test_cli.py .github/workflows/purge-inputs.yml docs/spec/02-api-contract.md docs/spec/13-privacy-security.md
git commit -m "feat(api): DELETE /v1/requests/{id}, explanation redaction and daily input purge"
```

---

## Track C — Model governance

### Task 6: Promotion rules and the shadow report

**Files:**
- Create: `apps/api/moderation_api/services/governance.py`, `apps/api/tests/test_governance.py`
- Modify: `apps/api/tests/helpers_governance.py`, `docs/spec/09-review-governance.md`

**Interfaces:**
- Consumes: `ModelVersion`, `ShadowPrediction`, `AuditLog` (Task 1); `write_audit` (Task 2); `DECIDED` (Task 4).
- Produces: constants `MIN_SHADOW_PREDICTIONS = 1000`, `MIN_AGREEMENT = 0.85`, `MAX_METRIC_DROP = 0.02`, `TARGET_STATUSES = ("shadow", "active", "retired")`; `class PromotionBlocked(Exception)` with `.reasons: list[str]`; `metric_regressions(candidate: dict, active: dict, max_drop=MAX_METRIC_DROP) -> list[str]`; `suite_failures(metrics: dict, detector: str) -> list[str]`; `percentile(values: list[int], q: float) -> int | None`; `shadow_agreement(db, version) -> tuple[int, float | None]`; `get_version(db, version) -> ModelVersion` (raises `LookupError`); `shadow_report(db, version) -> dict`; `promote(db, version, to, *, actor_id, note=None) -> ModelVersion`. Test helpers `GOOD_METRICS`, `add_version(db, version, status="candidate", metrics=None, detector="text", activated=False)`, `seed_shadow(db, version, n, agree, active_label="hate")`.

- [x] **Step 1: Test helpers**

Append to `apps/api/tests/helpers_governance.py` (add `from datetime import UTC` to the `datetime` import and `ModelVersion, ShadowPrediction` to the models import):

```python
GOOD_METRICS = {
    "overall": {"macro_f1": 0.80},
    "per_language": {"en": {"macro_f1": 0.78}, "ur": {"macro_f1": 0.85}},
    "robustness": {
        "passed": True,
        "mean_drop_points": 5.0,
        "max_drop_points": 12.0,
        "max_drop_attack": "leet",
    },
    "bias": {
        "templates": {
            "passed": True,
            "fpr_overall": 0.02,
            "max_group": "religion",
            "max_group_fpr": 0.08,
        }
    },
}


def add_version(
    db,
    version: str,
    status: str = "candidate",
    metrics: dict | None = None,
    detector: str = "text",
    activated: bool = False,
) -> None:
    db.add(
        ModelVersion(
            id=f"mv_{version}",
            detector=detector,
            version=version,
            artifact_uri=f"hf://example/{version}",
            metrics=GOOD_METRICS if metrics is None else metrics,
            status=status,
            activated_at=datetime.now(UTC) if activated or status == "active" else None,
        )
    )
    db.commit()


def seed_shadow(db, version: str, n: int, agree: int, active_label: str = "hate") -> None:
    """n live requests labelled `active_label`; the shadow model agrees on the first `agree`."""
    reqs = [make_request(f"req_{version}_{i}", label=active_label) for i in range(n)]
    db.add_all(reqs)
    db.flush()
    db.add_all(
        ShadowPrediction(
            id=f"shd_{version}_{i}",
            request_id=r.id,
            model_version=version,
            label=active_label if i < agree else "neutral",
            scores={},
            latency_ms=40 + i % 10,
        )
        for i, r in enumerate(reqs)
    )
    db.commit()
```

- [x] **Step 2: Write the failing tests**

`apps/api/tests/test_governance.py`:

```python
from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from moderation_api.db.models import AuditLog, ModelVersion, ReviewItem
from moderation_api.services.governance import (
    PromotionBlocked,
    metric_regressions,
    percentile,
    promote,
    shadow_report,
    suite_failures,
)
from tests.helpers_governance import GOOD_METRICS, add_version, seed_shadow


def _status(db, version):
    return db.scalar(select(ModelVersion.status).where(ModelVersion.version == version))


def test_metric_regressions():
    active = {
        "overall": {"macro_f1": 0.80},
        "per_language": {"en": {"macro_f1": 0.78}, "ur": {"macro_f1": 0.85}},
    }
    cand = {"overall": {"macro_f1": 0.78}, "per_language": {"en": {"macro_f1": 0.75}}}
    assert metric_regressions(cand, active) == [
        "per_language.en.macro_f1 0.7500 is 3.0 points below active 0.7800",
        "per_language.ur.macro_f1 missing from candidate metrics",
    ]  # overall dropped exactly 2.0 points: allowed


def test_suite_failures():
    assert suite_failures(GOOD_METRICS, "text") == []
    assert suite_failures({}, "text") == [
        "robustness suite missing from metrics.json",
        "bias suite missing from metrics.json",
    ]
    bad = {**GOOD_METRICS, "robustness": {**GOOD_METRICS["robustness"], "passed": False}}
    assert suite_failures(bad, "text")[0].startswith("robustness suite failed")
    assert suite_failures({}, "image") == []


def test_percentile_nearest_rank():
    assert percentile([], 0.5) is None
    assert percentile(list(range(40, 50)), 0.95) == 49
    assert percentile(list(range(40, 50)), 0.5) == 44


def test_bootstrap_candidate_to_active(db):
    add_version(db, "t1")
    mv = promote(db, "t1", "active", actor_id="u_admin")
    assert mv.status == "active" and mv.activated_at is not None
    row = db.query(AuditLog).filter_by(subject="t1").one()
    assert row.action == "model.status_changed"
    assert row.detail["from"] == "candidate" and row.detail["checks"] == {"bootstrap": True}


def test_candidate_must_shadow_when_an_active_exists(db):
    add_version(db, "t1", "active")
    add_version(db, "t2")
    with pytest.raises(PromotionBlocked, match="shadow first"):
        promote(db, "t2", "active", actor_id="u")


def test_one_shadow_per_detector(db):
    add_version(db, "t1", "shadow")
    add_version(db, "t2")
    with pytest.raises(PromotionBlocked, match="already in shadow"):
        promote(db, "t2", "shadow", actor_id="u")
    add_version(db, "i1", detector="image")
    assert promote(db, "i1", "shadow", actor_id="u").status == "shadow"


def test_activation_needs_1000_shadow_predictions(db, api_key):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow")
    seed_shadow(db, "t2", n=999, agree=999)
    with pytest.raises(PromotionBlocked) as e:
        promote(db, "t2", "active", actor_id="u")
    assert e.value.reasons == ["999 shadow predictions; need at least 1000"]


def test_activation_retires_previous_active(db, api_key):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow")
    seed_shadow(db, "t2", n=1000, agree=900)
    mv = promote(db, "t2", "active", actor_id="u_admin")
    assert mv.status == "active" and _status(db, "t1") == "retired"
    details = {a.subject: a.detail for a in db.query(AuditLog)}
    assert details["t1"] == {"from": "active", "to": "retired", "replaced_by": "t2"}
    assert details["t2"]["checks"] == {"n_shadow": 1000, "agreement": 0.9, "override": False}


def test_low_agreement_needs_override_note(db, api_key):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow")
    seed_shadow(db, "t2", n=1000, agree=800)
    with pytest.raises(PromotionBlocked, match="override note"):
        promote(db, "t2", "active", actor_id="u")
    mv = promote(db, "t2", "active", actor_id="u", note="disagreements reviewed: sarcasm fixes")
    assert mv.status == "active"
    row = db.query(AuditLog).filter_by(subject="t2").one()
    assert row.detail["checks"]["override"] is True and row.detail["note"].startswith("disagree")


def test_metric_regression_blocks_activation(db, api_key):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow", metrics={**GOOD_METRICS, "overall": {"macro_f1": 0.77}})
    seed_shadow(db, "t2", n=1000, agree=1000)
    with pytest.raises(PromotionBlocked, match="overall.macro_f1"):
        promote(db, "t2", "active", actor_id="u")
    assert _status(db, "t1") == "active"


def test_rollback_and_illegal_moves(db):
    add_version(db, "t0", "retired", activated=True)
    add_version(db, "t1", "active")
    add_version(db, "t9", "retired")
    with pytest.raises(PromotionBlocked, match="retired by promoting another"):
        promote(db, "t1", "retired", actor_id="u")
    with pytest.raises(PromotionBlocked, match="previously active"):
        promote(db, "t9", "active", actor_id="u")
    with pytest.raises(PromotionBlocked, match="cannot move retired to shadow"):
        promote(db, "t9", "shadow", actor_id="u")
    mv = promote(db, "t0", "active", actor_id="u")
    assert mv.status == "active" and mv.retired_at is None and _status(db, "t1") == "retired"
    with pytest.raises(LookupError):
        promote(db, "nope", "active", actor_id="u")


def test_shadow_report(db, api_key):
    add_version(db, "t2", "shadow")
    seed_shadow(db, "t2", n=10, agree=8)
    db.add(
        ReviewItem(
            id="rev_x",
            request_id="req_t2_9",
            reason="sampled",
            status="overturned",
            final_label="neutral",
            reviewed_at=datetime.now(UTC),
        )
    )
    db.commit()
    rep = shadow_report(db, "t2")
    assert rep["n_predictions"] == 10 and rep["agreement"] == 0.8
    assert rep["label_distribution"]["shadow"] == {
        "hate": 0.8,
        "offensive": 0.0,
        "harassment": 0.0,
        "neutral": 0.2,
    }
    assert rep["label_distribution"]["active"]["hate"] == 1.0
    assert rep["latency_ms"] == {
        "shadow_model_p50": 44,
        "shadow_model_p95": 49,
        "active_request_p50": 50,
        "active_request_p95": 50,
    }
    assert rep["review"] == {"n": 1, "shadow_accuracy": 1.0, "active_accuracy": 0.0}
    assert rep["min_predictions"] == 1000 and rep["min_agreement"] == 0.85
```

- [x] **Step 3: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_governance.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'moderation_api.services.governance'`.

- [x] **Step 4: Implement**

`apps/api/moderation_api/services/governance.py`:

```python
"""Model versions: promotion rules, the shadow report and start-up checks (spec 09)."""

import math
from collections import Counter
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from moderation_api.db.models import ModelVersion, RequestRecord, ReviewItem, ShadowPrediction
from moderation_api.detectors.base import LABELS
from moderation_api.services.audit import write_audit
from moderation_api.services.review import DECIDED

MIN_SHADOW_PREDICTIONS = 1000
MIN_AGREEMENT = 0.85
# DECISION: "2 points" on F1 values stored as fractions (0-1) = 0.02.
MAX_METRIC_DROP = 0.02
TARGET_STATUSES = ("shadow", "active", "retired")


class PromotionBlocked(Exception):
    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def _f1_values(m: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    overall = m.get("overall")
    if isinstance(overall, dict) and "macro_f1" in overall:
        out["overall.macro_f1"] = float(overall["macro_f1"])
    for group in ("per_language", "per_dataset"):
        for key, block in (m.get(group) or {}).items():
            if isinstance(block, dict) and "macro_f1" in block:
                out[f"{group}.{key}.macro_f1"] = float(block["macro_f1"])
    return out


def metric_regressions(
    candidate: dict, active: dict, max_drop: float = MAX_METRIC_DROP
) -> list[str]:
    # DECISION: "no metric worse by more than 2 points" covers every macro_f1 at overall,
    # per_language and per_dataset level of the active version; a missing one counts as worse.
    cand, act = _f1_values(candidate), _f1_values(active)
    out = []
    for key in sorted(act):
        if key not in cand:
            out.append(f"{key} missing from candidate metrics")
        elif act[key] - cand[key] > max_drop + 1e-9:
            drop = (act[key] - cand[key]) * 100
            out.append(f"{key} {cand[key]:.4f} is {drop:.1f} points below active {act[key]:.4f}")
    return out


def suite_failures(metrics: dict, detector: str) -> list[str]:
    # DECISION: the robustness and bias suites (spec 08) exist for the text detector only.
    if detector != "text":
        return []
    out = []
    rob = metrics.get("robustness")
    if not isinstance(rob, dict):
        out.append("robustness suite missing from metrics.json")
    elif not rob.get("passed"):
        out.append(
            f"robustness suite failed (mean drop {rob.get('mean_drop_points')}, "
            f"worst {rob.get('max_drop_attack')} {rob.get('max_drop_points')})"
        )
    tpl = (metrics.get("bias") or {}).get("templates")
    if not isinstance(tpl, dict):
        out.append("bias suite missing from metrics.json")
    elif not tpl.get("passed"):
        out.append(
            f"bias suite failed (FPR {tpl.get('fpr_overall')}, "
            f"worst group {tpl.get('max_group')} {tpl.get('max_group_fpr')})"
        )
    return out


def percentile(values: list[int], q: float) -> int | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def get_version(db: Session, version: str) -> ModelVersion:
    mv = db.scalar(select(ModelVersion).where(ModelVersion.version == version))
    if mv is None:
        raise LookupError(version)
    return mv


def shadow_agreement(db: Session, version: str) -> tuple[int, float | None]:
    n = db.scalar(
        select(func.count())
        .select_from(ShadowPrediction)
        .where(ShadowPrediction.model_version == version)
    )
    agree = db.scalar(
        select(func.count())
        .select_from(ShadowPrediction)
        .join(RequestRecord, RequestRecord.id == ShadowPrediction.request_id)
        .where(ShadowPrediction.model_version == version)
        .where(ShadowPrediction.label == RequestRecord.label)
    )
    return n or 0, (agree / n if n else None)


def _distribution(labels: list[str]) -> dict[str, float]:
    c = Counter(labels)
    return {lbl: round(c[lbl] / len(labels), 4) if labels else 0.0 for lbl in LABELS}


def _accuracy(pairs: list[tuple[str, str]]) -> float | None:
    return round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else None


def shadow_report(db: Session, version: str) -> dict:
    mv = get_version(db, version)
    rows = db.execute(
        select(
            ShadowPrediction.label,
            ShadowPrediction.latency_ms,
            RequestRecord.label,
            RequestRecord.latency_ms,
            ReviewItem.status,
            ReviewItem.final_label,
        )
        .join(RequestRecord, RequestRecord.id == ShadowPrediction.request_id)
        .outerjoin(ReviewItem, ReviewItem.request_id == ShadowPrediction.request_id)
        .where(ShadowPrediction.model_version == version)
    ).all()
    n, agreement = shadow_agreement(db, version)
    reviewed = [r for r in rows if r[4] in DECIDED and r[5]]
    return {
        "version": mv.version,
        "detector": mv.detector,
        "status": mv.status,
        "n_predictions": n,
        "agreement": None if agreement is None else round(agreement, 4),
        "label_distribution": {
            "shadow": _distribution([r[0] for r in rows]),
            "active": _distribution([r[2] for r in rows]),
        },
        # DECISION: shadow time is the model call alone; active time is the whole request.
        "latency_ms": {
            "shadow_model_p50": percentile([r[1] for r in rows], 0.5),
            "shadow_model_p95": percentile([r[1] for r in rows], 0.95),
            "active_request_p50": percentile([r[3] for r in rows], 0.5),
            "active_request_p95": percentile([r[3] for r in rows], 0.95),
        },
        "review": {
            "n": len(reviewed),
            "shadow_accuracy": _accuracy([(r[0], r[5]) for r in reviewed]),
            "active_accuracy": _accuracy([(r[2], r[5]) for r in reviewed]),
        },
        "min_predictions": MIN_SHADOW_PREDICTIONS,
        "min_agreement": MIN_AGREEMENT,
    }


def _activation_checks(
    db: Session, mv: ModelVersion, active: ModelVersion | None, note: str | None
) -> dict:
    n, agreement = shadow_agreement(db, mv.version)
    reasons = []
    if n < MIN_SHADOW_PREDICTIONS:
        reasons.append(f"{n} shadow predictions; need at least {MIN_SHADOW_PREDICTIONS}")
    low = agreement is None or agreement < MIN_AGREEMENT
    if low and not note:
        shown = "n/a" if agreement is None else f"{agreement:.1%}"
        reasons.append(
            f"agreement with active {shown} is below {MIN_AGREEMENT:.0%}; "
            "give an override note to proceed"
        )
    if active is not None:
        reasons += metric_regressions(mv.metrics or {}, active.metrics or {})
    reasons += suite_failures(mv.metrics or {}, mv.detector)
    if reasons:
        raise PromotionBlocked(reasons)
    return {
        "n_shadow": n,
        "agreement": None if agreement is None else round(agreement, 4),
        "override": bool(low and note),
    }


def promote(
    db: Session, version: str, to: str, *, actor_id: str, note: str | None = None
) -> ModelVersion:
    if to not in TARGET_STATUSES:
        raise PromotionBlocked([f"unknown target status {to!r}"])
    mv = get_version(db, version)
    frm = mv.status
    active = db.scalar(
        select(ModelVersion).where(
            ModelVersion.detector == mv.detector, ModelVersion.status == "active"
        )
    )
    checks: dict = {}
    if (frm, to) == ("candidate", "shadow"):
        other = db.scalar(
            select(ModelVersion.version).where(
                ModelVersion.detector == mv.detector, ModelVersion.status == "shadow"
            )
        )
        if other:
            raise PromotionBlocked([f"{other} is already in shadow for {mv.detector}; retire it first"])
    elif (frm, to) == ("candidate", "active"):
        if active is not None:
            raise PromotionBlocked(["a candidate must run in shadow first"])
        # DECISION: the first version of a detector has nothing to shadow against (bootstrap).
        checks = {"bootstrap": True}
    elif (frm, to) == ("shadow", "active"):
        checks = _activation_checks(db, mv, active, note)
    elif (frm, to) == ("retired", "active"):
        if mv.activated_at is None:
            raise PromotionBlocked(["only a previously active version can be rolled back to"])
        checks = {"rollback": True}
    elif to == "retired" and frm in ("candidate", "shadow"):
        pass
    elif (frm, to) == ("active", "retired"):
        raise PromotionBlocked(
            ["the active version is retired by promoting another version to active"]
        )
    else:
        raise PromotionBlocked([f"cannot move {frm} to {to}"])

    now = datetime.now(UTC)
    if to == "active":
        if active is not None:
            active.status, active.retired_at = "retired", now
            write_audit(
                db,
                actor_id=actor_id,
                action="model.status_changed",
                subject=active.version,
                detail={"from": "active", "to": "retired", "replaced_by": mv.version},
            )
            db.flush()  # free the one-active index slot before taking it
        mv.activated_at, mv.retired_at = now, None
    elif to == "retired":
        mv.retired_at = now
    mv.status = to
    write_audit(
        db,
        actor_id=actor_id,
        action="model.status_changed",
        subject=mv.version,
        detail={"from": frm, "to": to, "note": note, "checks": checks},
    )
    db.commit()
    return mv
```

- [x] **Step 5: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_governance.py -q`
Expected: PASS.

- [x] **Step 6: Spec 09**

In `docs/spec/09-review-governance.md`, under "Model versioning and promotion" add:

```markdown
<!-- added during Phase 3 -->
Allowed transitions (enforced by `services/governance.py`, used by both the console and the CLI; every change writes `model.status_changed` to the audit log):

| from | to | rule |
| --- | --- | --- |
| candidate | shadow | at most one shadow per detector |
| candidate | active | only when the detector has no active version (bootstrap) |
| shadow | active | ≥ 1,000 shadow predictions; agreement with the live label ≥ 85% or an override note; every `macro_f1` under `overall`, `per_language`, `per_dataset` of the active version's metrics no more than 0.02 above the candidate's (missing = worse); for `text`, `robustness.passed` and `bias.templates.passed` true |
| retired | active | only a version that was active before (rollback; no gates) |
| candidate, shadow | retired | always |
| active | retired | refused: promote another version instead |

Shadow report fields: `n_predictions`, `agreement`, `label_distribution` (shadow vs live label), `latency_ms` (shadow model p50/p95 vs whole live request p50/p95), `review` (accuracy of shadow and live labels on items reviewed `agreed`/`overturned`).
```

- [x] **Step 7: Commit**

```bash
git add apps/api/moderation_api/services/governance.py apps/api/tests/test_governance.py apps/api/tests/helpers_governance.py docs/spec/09-review-governance.md
git commit -m "feat(api): model promotion rules, rollback and shadow report"
```

### Task 7: Model endpoints and governance CLI

**Files:**
- Create: `apps/api/moderation_api/schemas/models.py`, `apps/api/moderation_api/routers/models.py`, `apps/api/tests/test_models_api.py`
- Modify: `apps/api/moderation_api/main.py`, `apps/api/moderation_api/cli.py`, `apps/api/tests/test_cli.py`, `docs/spec/02-api-contract.md`

**Interfaces:**
- Consumes: `promote`, `shadow_report`, `get_version`, `PromotionBlocked` (Task 6); `require_admin` (Task 2); `ApiError(extra=)` (Task 2).
- Produces: `GET /v1/models?detector=` → `[ModelVersionOut]` (newest first); `GET /v1/models/{version}/shadow-report` → `ShadowReportOut`; `POST /v1/models/{version}/promote` `{to, note?}` → `ModelVersionOut`, `409 promotion_blocked` with `reasons`; CLI `models [--detector]`, `promote VERSION {shadow,active,retired} [--note] [--actor]`, `shadow-report VERSION`. `ModelVersionOut` fields: `id, detector, version, artifact_uri, status, metrics, training_data_hash, created_at, activated_at, retired_at`.

- [x] **Step 1: Write the failing tests**

`apps/api/tests/test_models_api.py`:

```python
from tests.helpers_governance import add_version


def test_models_need_admin(client, console_headers):
    assert client.get("/v1/models", headers=console_headers()).status_code == 403


def test_list_promote_and_report(client, console_headers, db):
    add_version(db, "t1")
    add_version(db, "i1", detector="image")
    h = console_headers("u_admin", "admin")
    assert [m["version"] for m in client.get("/v1/models?detector=text", headers=h).json()] == ["t1"]
    r = client.post("/v1/models/t1/promote", json={"to": "shadow"}, headers=h)
    assert r.status_code == 200 and r.json()["status"] == "shadow"
    rep = client.get("/v1/models/t1/shadow-report", headers=h).json()
    assert rep["n_predictions"] == 0 and rep["agreement"] is None and rep["min_predictions"] == 1000


def test_blocked_promotion_is_409_with_reasons(client, console_headers, db):
    add_version(db, "t1", "active")
    add_version(db, "t2", "shadow")
    r = client.post(
        "/v1/models/t2/promote", json={"to": "active"}, headers=console_headers("u_admin", "admin")
    )
    assert r.status_code == 409 and r.json()["type"].endswith("/promotion_blocked")
    assert r.json()["reasons"] == [
        "0 shadow predictions; need at least 1000",
        "agreement with active n/a is below 85%; give an override note to proceed",
    ]


def test_unknown_version_and_bad_target(client, console_headers):
    h = console_headers("u_admin", "admin")
    assert client.post("/v1/models/nope/promote", json={"to": "shadow"}, headers=h).status_code == 404
    assert client.get("/v1/models/nope/shadow-report", headers=h).status_code == 404
    assert client.post("/v1/models/x/promote", json={"to": "deleted"}, headers=h).status_code == 400
```

Append to `apps/api/tests/test_cli.py` (add `import json` and `from tests.helpers_governance import add_version` to the imports at the top):

```python
def test_cli_models_promote_and_report(app, capsys, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    with app.state.session_factory() as db:
        add_version(db, "t1")
    main(["promote", "t1", "active", "--actor", "cli:test"])
    assert "t1: candidate -> active" in capsys.readouterr().out
    main(["models"])
    assert "t1\ttext\tactive" in capsys.readouterr().out
    main(["shadow-report", "t1"])
    assert json.loads(capsys.readouterr().out)["n_predictions"] == 0
    with app.state.session_factory() as db:
        add_version(db, "t2")
    with pytest.raises(SystemExit) as e:
        main(["promote", "t2", "active"])
    assert e.value.code == 1 and "shadow first" in capsys.readouterr().out
```

- [x] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_models_api.py tests/test_cli.py -q`
Expected: FAIL — 404 on `/v1/models`, `invalid choice: 'promote'`.

- [x] **Step 3: Schemas and router**

`apps/api/moderation_api/schemas/models.py`:

```python
from typing import Literal

from pydantic import BaseModel, Field


class ModelVersionOut(BaseModel):
    id: str
    detector: str
    version: str
    artifact_uri: str
    status: Literal["candidate", "shadow", "active", "retired"]
    metrics: dict
    training_data_hash: str
    created_at: str | None
    activated_at: str | None
    retired_at: str | None


class PromoteIn(BaseModel):
    to: Literal["shadow", "active", "retired"]
    note: str | None = Field(default=None, max_length=500)


class ShadowReportOut(BaseModel):
    version: str
    detector: str
    status: str
    n_predictions: int
    agreement: float | None
    label_distribution: dict[str, dict[str, float]]
    latency_ms: dict[str, int | None]
    review: dict[str, float | int | None]
    min_predictions: int
    min_agreement: float
```

`apps/api/moderation_api/routers/models.py`:

```python
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from moderation_api.auth_console import require_admin
from moderation_api.db.models import ModelVersion, User
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.schemas.models import ModelVersionOut, PromoteIn, ShadowReportOut
from moderation_api.services.governance import PromotionBlocked, promote, shadow_report

router = APIRouter(prefix="/v1/models")


def _iso(dt) -> str | None:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


def to_out(mv: ModelVersion) -> ModelVersionOut:
    return ModelVersionOut(
        id=mv.id,
        detector=mv.detector,
        version=mv.version,
        artifact_uri=mv.artifact_uri,
        status=mv.status,
        metrics=mv.metrics or {},
        training_data_hash=mv.training_data_hash or "",
        created_at=_iso(mv.created_at),
        activated_at=_iso(mv.activated_at),
        retired_at=_iso(mv.retired_at),
    )


@router.get("", response_model=list[ModelVersionOut])
def list_models(
    detector: str | None = None,
    _user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[ModelVersionOut]:
    q = select(ModelVersion).order_by(ModelVersion.created_at.desc(), ModelVersion.version)
    if detector:
        q = q.where(ModelVersion.detector == detector)
    return [to_out(mv) for mv in db.scalars(q)]


@router.get("/{version}/shadow-report", response_model=ShadowReportOut)
def get_shadow_report(
    version: str, _user: User = Depends(require_admin), db: Session = Depends(get_db)
) -> ShadowReportOut:
    try:
        return ShadowReportOut(**shadow_report(db, version))
    except LookupError as e:
        raise ApiError(404, "not_found", f"model version {version} not found") from e


@router.post("/{version}/promote", response_model=ModelVersionOut)
def post_promote(
    version: str,
    body: PromoteIn,
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> ModelVersionOut:
    try:
        mv = promote(db, version, body.to, actor_id=user.id, note=body.note)
    except LookupError as e:
        raise ApiError(404, "not_found", f"model version {version} not found") from e
    except PromotionBlocked as e:
        db.rollback()
        raise ApiError(
            409, "promotion_blocked", "; ".join(e.reasons), extra={"reasons": e.reasons}
        ) from e
    return to_out(mv)
```

In `apps/api/moderation_api/main.py` change the router import to `from moderation_api.routers import feedback, health, keys, me, models, moderate, requests, review, usage` and add `app.include_router(models.router)` after `app.include_router(review.router)`.

- [x] **Step 4: CLI**

In `apps/api/moderation_api/cli.py` add `import json`, `from sqlalchemy import select`, `from moderation_api.db.models import ModelVersion` (extend the existing models import) and `from moderation_api.services.governance import PromotionBlocked, get_version, promote, shadow_report`, plus:

```python
def list_models(args) -> None:
    with _session_factory()() as db:
        q = select(ModelVersion).order_by(ModelVersion.created_at.desc(), ModelVersion.version)
        if args.detector:
            q = q.where(ModelVersion.detector == args.detector)
        for mv in db.scalars(q):
            print(f"{mv.version}\t{mv.detector}\t{mv.status}\t{mv.artifact_uri}")


def promote_cmd(args) -> None:
    with _session_factory()() as db:
        try:
            frm = get_version(db, args.version).status
            mv = promote(db, args.version, args.status, actor_id=args.actor, note=args.note)
        except LookupError:
            print(f"model version {args.version} not found")
            sys.exit(1)
        except PromotionBlocked as e:
            print("promotion blocked:")
            for reason in e.reasons:
                print(f"  - {reason}")
            sys.exit(1)
    print(f"{mv.version}: {frm} -> {mv.status}")


def report_cmd(args) -> None:
    with _session_factory()() as db:
        try:
            print(json.dumps(shadow_report(db, args.version), indent=2))
        except LookupError:
            print(f"model version {args.version} not found")
            sys.exit(1)
```

and in `main()`:

```python
    m = sub.add_parser("models", help="list model versions")
    m.add_argument("--detector")
    m.set_defaults(fn=list_models)
    pr = sub.add_parser("promote", help="change a model version's status (audited)")
    pr.add_argument("version")
    pr.add_argument("status", choices=["shadow", "active", "retired"])
    pr.add_argument("--note", help="override note when shadow agreement is below 85%")
    pr.add_argument("--actor", default=_default_actor())
    pr.set_defaults(fn=promote_cmd)
    sr = sub.add_parser("shadow-report", help="print the shadow report as JSON")
    sr.add_argument("version")
    sr.set_defaults(fn=report_cmd)
```

- [x] **Step 5: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_models_api.py tests/test_cli.py -q`
Expected: PASS. Then `make test` and `make lint` — PASS.

- [x] **Step 6: Spec 02**

In `docs/spec/02-api-contract.md` after the Review section add:

```markdown
## Model versions (console-only, role `admin`)

<!-- added during Phase 3 -->

- `GET /v1/models?detector=text` → `[ModelVersion]`, newest first. `ModelVersion`: `{ "id", "detector", "version", "artifact_uri", "status": "candidate | shadow | active | retired", "metrics": {…metrics.json}, "training_data_hash", "created_at", "activated_at", "retired_at" }`.
- `GET /v1/models/{version}/shadow-report` → `{ "version", "detector", "status", "n_predictions", "agreement", "label_distribution": { "shadow": {label: share}, "active": {label: share} }, "latency_ms": { "shadow_model_p50", "shadow_model_p95", "active_request_p50", "active_request_p95" }, "review": { "n", "shadow_accuracy", "active_accuracy" }, "min_predictions": 1000, "min_agreement": 0.85 }`.
- `POST /v1/models/{version}/promote` `{ "to": "shadow | active | retired", "note": "optional override note" }` → `200 ModelVersion`. Rules in `09-review-governance.md`. `409 promotion_blocked` with `reasons: [string]` when a rule is not met; `404 not_found`.
- The same actions exist on the command line: `python -m moderation_api.cli models | promote <version> <status> [--note] | shadow-report <version>`.
```

- [x] **Step 7: Commit**

```bash
git add apps/api/moderation_api/schemas/models.py apps/api/moderation_api/routers/models.py apps/api/moderation_api/main.py apps/api/moderation_api/cli.py apps/api/tests/test_models_api.py apps/api/tests/test_cli.py docs/spec/02-api-contract.md
git commit -m "feat(api): model version endpoints and governance CLI (models, promote, shadow-report)"
```

### Task 8: Shadow runner

**Files:**
- Create: `apps/api/moderation_api/services/shadow.py`, `apps/api/tests/test_shadow.py`
- Modify: `apps/api/moderation_api/settings.py`, `apps/api/moderation_api/detectors/stub.py`, `apps/api/moderation_api/detectors/registry.py`, `apps/api/moderation_api/routers/moderate.py`, `apps/api/scripts/fetch_artifacts.py`, `apps/api/.env.example`, `apps/api/tests/test_detectors.py`, `apps/api/tests/test_fetch_artifacts.py`, `docs/spec/09-review-governance.md`

**Interfaces:**
- Consumes: `ShadowPrediction` (Task 1).
- Produces: settings `shadow_text_detector: str = "none"` (`none|stub|onnx`), `shadow_text_model_path: str = "./artifacts/text-shadow"`; `StubTextDetector(version: str | None = None)`; stub shadow version string `"text-stub-shadow-0.0.2"`; `DetectorRegistry.shadow(name) -> Detector | None`, `.versions() -> dict[str, str]`, `.shadow_versions() -> dict[str, str]`; `run_shadow(app, request_id: str, name: str, inp: DetectorInput) -> None`; `fetch_artifacts` downloads `text-shadow/` when `SHADOW_TEXT_DETECTOR=onnx`.

- [x] **Step 1: Write the failing tests**

`apps/api/tests/test_shadow.py`:

```python
import pytest

from moderation_api.db.models import ShadowPrediction


@pytest.fixture
def settings(settings):
    settings.shadow_text_detector = "stub"
    return settings


def test_live_request_is_also_scored_by_the_shadow(client, auth, db):
    r = client.post("/v1/moderate/text", json={"text": "you stubhate them"}, headers=auth)
    assert r.status_code == 200 and r.json()["model_version"] == "text-stub-0.0.1"
    row = db.query(ShadowPrediction).one()
    assert row.request_id == r.json()["request_id"]
    assert row.model_version == "text-stub-shadow-0.0.2" and row.label == "hate"
    assert row.latency_ms >= 0 and abs(sum(row.scores.values()) - 1.0) < 0.01


def test_shadow_failure_does_not_touch_the_response(client, auth, db, app, monkeypatch):
    def boom(_inp):
        raise RuntimeError("shadow down")

    monkeypatch.setattr(app.state.registry.shadow("text"), "predict", boom)
    r = client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth)
    assert r.status_code == 200 and db.query(ShadowPrediction).count() == 0


def test_registry_reports_versions(app):
    assert app.state.registry.versions() == {"text": "text-stub-0.0.1"}
    assert app.state.registry.shadow_versions() == {"text": "text-stub-shadow-0.0.2"}
```

Append to `apps/api/tests/test_detectors.py`:

```python
def test_no_shadow_detector_by_default(app):
    assert app.state.registry.shadow("text") is None
    assert app.state.registry.shadow_versions() == {}
```

Append to `apps/api/tests/test_fetch_artifacts.py`:

```python
def test_downloads_shadow_text(tmp_path):
    text_dir = tmp_path / "artifacts" / "text"
    text_dir.mkdir(parents=True)
    (text_dir / "model.onnx").write_bytes(b"x")
    calls = []
    env = {
        "TEXT_DETECTOR": "onnx",
        "TEXT_MODEL_PATH": str(text_dir),
        "SHADOW_TEXT_DETECTOR": "onnx",
        "SHADOW_TEXT_MODEL_PATH": str(tmp_path / "artifacts" / "text-shadow"),
        "HF_MODEL_REPO": "o/r",
    }
    assert fa.fetch(env, download=lambda **kw: calls.append(kw)) == "downloaded"
    assert set(calls[0]["allow_patterns"]) == {"text-shadow/*", "text-shadow/**"}
    assert calls[0]["local_dir"] == str(tmp_path / "artifacts")
```

- [x] **Step 2: Run tests to verify they fail**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_shadow.py tests/test_detectors.py tests/test_fetch_artifacts.py -q`
Expected: FAIL — `AttributeError: 'DetectorRegistry' object has no attribute 'shadow'` (and the settings fixture override fails to set an unknown field: `ValueError: "Settings" object has no field "shadow_text_detector"`).

- [x] **Step 3: Settings and stub**

In `apps/api/moderation_api/settings.py` add after `text_explanations`:

```python
    # Phase 3: a second text model scored on every live text request (spec 09, shadow).
    shadow_text_detector: str = "none"  # none | stub | onnx
    shadow_text_model_path: str = "./artifacts/text-shadow"
```

In `apps/api/moderation_api/detectors/stub.py` replace `__init__`:

```python
    def __init__(self, version: str | None = None) -> None:
        self._loaded = False
        if version:
            self.version = version
```

In `apps/api/.env.example` add the lines `SHADOW_TEXT_DETECTOR=none` and `SHADOW_TEXT_MODEL_PATH=./artifacts/text-shadow`.

- [x] **Step 4: Registry**

In `apps/api/moderation_api/detectors/registry.py`:
- add `SHADOW_STUB_VERSION = "text-stub-shadow-0.0.2"` under `_KNOWN`;
- in `__init__` add `self._shadows: dict[str, Detector] = {}`;
- replace the text-detector block at the top of `load_all` (from `if s.text_detector == "stub":` through `self._detectors["text"] = det`) with:

```python
        det = self._text_detector(s.text_detector, s.text_model_path)
        det.load()
        self._detectors["text"] = det
```

- at the end of `load_all` (after the image block) add:

```python
        if s.shadow_text_detector != "none":
            shadow = self._text_detector(
                s.shadow_text_detector, s.shadow_text_model_path, shadow=True
            )
            shadow.load()
            self._shadows["text"] = shadow
```

- add the methods:

```python
    def _text_detector(self, kind: str, path: str, *, shadow: bool = False) -> Detector:
        s = self._settings
        if kind == "stub":
            from moderation_api.detectors.stub import StubTextDetector

            return StubTextDetector(version=SHADOW_STUB_VERSION if shadow else None)
        if kind == "onnx":
            from moderation_api.detectors.text_onnx import OnnxTextDetector

            return OnnxTextDetector(
                path,
                threads=s.onnx_threads,
                model_file=s.text_model_file,
                # A shadow never computes explanations: nobody reads them.
                defer_explanations=shadow or s.text_explanations == "deferred",
            )
        prefix = "SHADOW_TEXT_DETECTOR" if shadow else "TEXT_DETECTOR"
        raise ValueError(f"unknown {prefix}={kind!r}")

    def shadow(self, name: str) -> Detector | None:
        return self._shadows.get(name)

    def versions(self) -> dict[str, str]:
        return {name: d.version for name, d in self._detectors.items()}

    def shadow_versions(self) -> dict[str, str]:
        return {name: d.version for name, d in self._shadows.items()}
```

(If Phase 2 changed the `OnnxTextDetector(...)` arguments in `load_all`, carry those arguments into `_text_detector` unchanged and keep only the `defer_explanations` line above as new.)

- [x] **Step 5: Shadow service and wiring**

`apps/api/moderation_api/services/shadow.py`:

```python
import logging
from time import perf_counter

from fastapi import FastAPI

from moderation_api.db.models import ShadowPrediction
from moderation_api.detectors.base import DetectorInput
from moderation_api.ids import new_id

log = logging.getLogger(__name__)


def run_shadow(app: FastAPI, request_id: str, name: str, inp: DetectorInput) -> None:
    """Score a live request with the shadow model after the response is sent (spec 09).

    Failures are logged and dropped: the shadow never affects callers.
    """
    det = app.state.registry.shadow(name)
    if det is None:
        return
    t0 = perf_counter()
    try:
        out = det.predict(inp)
    except Exception:
        log.exception("shadow %s failed for %s", name, request_id)
        return
    latency_ms = int((perf_counter() - t0) * 1000)
    with app.state.session_factory() as db:
        db.add(
            ShadowPrediction(
                id=new_id("shd"),
                request_id=request_id,
                model_version=out.model_version,
                label=out.label,
                scores=dict(out.scores),
                latency_ms=latency_ms,
            )
        )
        db.commit()
```

In `apps/api/moderation_api/routers/moderate.py` import `from moderation_api.services.shadow import run_shadow` and in `moderate_text`, directly after the `record_request(...)` call (new lines only):

```python
    if registry.shadow("text") is not None:
        # Runs after the response is sent; the shadow sees exactly the live input.
        background.add_task(run_shadow, request.app, request_id, "text", inp)
```

- [x] **Step 6: Artifact download**

In `apps/api/scripts/fetch_artifacts.py`:
- in the docstring add: "`SHADOW_TEXT_DETECTOR=onnx` also downloads `text-shadow/` into `SHADOW_TEXT_MODEL_PATH` (default `./artifacts/text-shadow`, same parent as the text directory)." and add `SHADOW_TEXT_DETECTOR, SHADOW_TEXT_MODEL_PATH` to the Env line;
- after `image_dir = ...` add `shadow_dir = Path(env.get("SHADOW_TEXT_MODEL_PATH") or "./artifacts/text-shadow")`;
- after the image `patterns +=` block add:

```python
    if env.get("SHADOW_TEXT_DETECTOR", "none") == "onnx" and not (shadow_dir / "model.onnx").exists():
        patterns += ["text-shadow/*", "text-shadow/**"]
```

- extend `needed` with `or env.get("SHADOW_TEXT_DETECTOR") == "onnx"`. (`root` already resolves to the text directory's parent because `"text-shadow/*"` starts with `"text"`.)

- [x] **Step 7: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_shadow.py tests/test_detectors.py tests/test_fetch_artifacts.py tests/test_moderate_text.py -q`
Expected: PASS. Then `make test` — PASS.

- [x] **Step 8: Spec 09**

Under step 2 of "Model versioning and promotion" in `docs/spec/09-review-governance.md` add:

```markdown
<!-- added during Phase 3 -->
The shadow model is configured at deploy time, not loaded by the database change: `SHADOW_TEXT_DETECTOR=onnx` and `SHADOW_TEXT_MODEL_PATH` (artifact folder `text-shadow/` in `HF_MODEL_REPO`) load it at start next to the active text model. Promote the version to `shadow` first, then set the variables and restart. Each live text request is scored by it in a background task after the response; failures are logged and dropped. Only the text detector has a shadow in Phase 3. The shadow adds one model call per request on the same CPU, so watch p95 latency while it runs.
```

- [x] **Step 9: Commit**

```bash
git add apps/api/moderation_api/services/shadow.py apps/api/moderation_api/settings.py apps/api/moderation_api/detectors/stub.py apps/api/moderation_api/detectors/registry.py apps/api/moderation_api/routers/moderate.py apps/api/scripts/fetch_artifacts.py apps/api/.env.example apps/api/tests/test_shadow.py apps/api/tests/test_detectors.py apps/api/tests/test_fetch_artifacts.py docs/spec/09-review-governance.md
git commit -m "feat(api): shadow text detector scored on live requests"
```

### Task 9: `ENFORCE_ACTIVE_VERSION`

**Files:**
- Create: `apps/api/tests/test_enforce_version.py`
- Modify: `apps/api/moderation_api/services/governance.py`, `apps/api/moderation_api/main.py`

**Interfaces:**
- Consumes: `DetectorRegistry.versions()`, `.shadow_versions()` (Task 8); `Settings.enforce_active_version` (exists, default `False`).
- Produces: `version_problems(db, loaded: dict[str, str], shadows: dict[str, str]) -> list[str]`; `create_app` raises `RuntimeError("ENFORCE_ACTIVE_VERSION: refusing to start: …")` when it is non-empty.

- [x] **Step 1: Write the failing test**

`apps/api/tests/test_enforce_version.py`:

```python
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from moderation_api.db.base import Base
from moderation_api.db.models import ModelVersion
from moderation_api.main import create_app
from moderation_api.settings import Settings


def _db(tmp_path, rows) -> str:
    url = f"sqlite:///{(tmp_path / 'enforce.sqlite').as_posix()}"
    eng = create_engine(url)
    Base.metadata.create_all(eng)
    with Session(eng) as s:
        s.add_all(rows)
        s.commit()
    eng.dispose()
    return url


def _settings(url, **kw) -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        text_detector="stub",
        database_url=url,
        enforce_active_version=True,
        **kw,
    )


def _mv(version, status, detector="text"):
    return ModelVersion(
        id=f"mv_{version}", detector=detector, version=version, artifact_uri="x", status=status
    )


def test_refuses_without_an_active_row(tmp_path):
    with pytest.raises(RuntimeError, match="no active text version"):
        create_app(_settings(_db(tmp_path, [])))


def test_refuses_when_loaded_artifact_is_not_active(tmp_path):
    url = _db(tmp_path, [_mv("text-other", "active"), _mv("text-stub-0.0.1", "retired")])
    with pytest.raises(RuntimeError, match="text-stub-0.0.1 is not the active version text-other"):
        create_app(_settings(url))


def test_shadow_artifact_must_be_in_shadow_status(tmp_path):
    url = _db(tmp_path, [_mv("text-stub-0.0.1", "active")])
    with pytest.raises(RuntimeError, match="shadow text artifact text-stub-shadow-0.0.2"):
        create_app(_settings(url, shadow_text_detector="stub"))


def test_starts_when_versions_match(tmp_path):
    url = _db(
        tmp_path, [_mv("text-stub-0.0.1", "active"), _mv("text-stub-shadow-0.0.2", "shadow")]
    )
    app = create_app(_settings(url, shadow_text_detector="stub"))
    assert TestClient(app).get("/health").status_code == 200


def test_not_enforced_by_default(tmp_path):
    url = _db(tmp_path, [])
    create_app(Settings(_env_file=None, env="test", text_detector="stub", database_url=url))
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_enforce_version.py -q`
Expected: FAIL — the three `pytest.raises(RuntimeError)` tests fail with "DID NOT RAISE".

- [x] **Step 3: Implement**

Append to `apps/api/moderation_api/services/governance.py`:

```python
def version_problems(db: Session, loaded: dict[str, str], shadows: dict[str, str]) -> list[str]:
    """Why the loaded artifacts do not match model_versions (empty when they do)."""
    out = []
    for name, version in sorted(loaded.items()):
        row = db.scalar(
            select(ModelVersion).where(
                ModelVersion.detector == name, ModelVersion.status == "active"
            )
        )
        if row is None:
            out.append(f"no active {name} version in model_versions (loaded {version})")
        elif row.version != version:
            out.append(
                f"loaded {name} artifact {version} is not the active version {row.version}"
            )
    for name, version in sorted(shadows.items()):
        row = db.scalar(select(ModelVersion).where(ModelVersion.version == version))
        if row is None or row.detector != name or row.status != "shadow":
            out.append(f"shadow {name} artifact {version} is not a {name} version in shadow status")
    return out
```

In `apps/api/moderation_api/main.py` import `from moderation_api.services.governance import version_problems` and after `app.state.registry = registry` add:

```python
    if settings.enforce_active_version:
        with app.state.session_factory() as db:
            problems = version_problems(db, registry.versions(), registry.shadow_versions())
        if problems:
            raise RuntimeError("ENFORCE_ACTIVE_VERSION: refusing to start: " + "; ".join(problems))
```

- [x] **Step 4: Run tests to verify they pass**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_enforce_version.py -q`
Expected: PASS. Then `make test` and `make lint` — PASS.

- [x] **Step 5: Commit**

```bash
git add apps/api/moderation_api/services/governance.py apps/api/moderation_api/main.py apps/api/tests/test_enforce_version.py
git commit -m "feat(api): ENFORCE_ACTIVE_VERSION refuses to start on artifact/registry mismatch"
```

---

## Track D — Retraining loop (ml)

### Task 10: `register.py` writes an audit row

**Files:**
- Create: `ml/tests/test_register.py`
- Modify: `ml/moderation_ml/export/register.py`

**Interfaces:**
- Consumes: tables `model_versions`, `audit_log` (Task 1).
- Produces: `register.main(["--artifact", DIR, "--uri", URI, "--detector", D, "--actor", A])` inserts a `candidate` row and an `audit_log` row (`action = "model.registered"`, `subject = version`, `detail = {"detector", "artifact_uri"}`) in one transaction.

- [ ] **Step 1: Write the failing test**

`ml/tests/test_register.py`:

```python
import json

from sqlalchemy import create_engine, text

from moderation_ml.export import register

DDL = [
    "CREATE TABLE model_versions (id TEXT PRIMARY KEY, detector TEXT NOT NULL, "
    "version TEXT UNIQUE NOT NULL, artifact_uri TEXT NOT NULL, metrics JSON NOT NULL, "
    "training_data_hash TEXT NOT NULL, status TEXT NOT NULL, activated_at TIMESTAMP, "
    "retired_at TIMESTAMP, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP NOT NULL)",
    "CREATE TABLE audit_log (id TEXT PRIMARY KEY, actor_id TEXT NOT NULL, action TEXT NOT NULL, "
    "subject TEXT NOT NULL, detail JSON NOT NULL, "
    "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP NOT NULL)",
]


def test_register_writes_candidate_and_audit(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'r.sqlite').as_posix()}"
    eng = create_engine(url)
    with eng.begin() as c:
        for stmt in DDL:
            c.execute(text(stmt))
    art = tmp_path / "text"
    art.mkdir()
    (art / "version.txt").write_text("text-xlmr-2026.12.10-abcd\n")
    (art / "metrics.json").write_text(json.dumps({"overall": {"macro_f1": 0.8}, "data_hash": "d1"}))
    monkeypatch.setenv("DATABASE_URL", url)
    uri = "hf://owner/moderation-artifacts/versions/text-xlmr-2026.12.10-abcd"
    register.main(["--artifact", str(art), "--uri", uri, "--actor", "owner"])
    with eng.connect() as c:
        mv = c.execute(text("SELECT status, training_data_hash FROM model_versions")).one()
        au = c.execute(text("SELECT id, actor_id, action, subject, detail FROM audit_log")).one()
    assert tuple(mv) == ("candidate", "d1")
    assert au[0].startswith("aud_") and tuple(au[1:4]) == (
        "owner",
        "model.registered",
        "text-xlmr-2026.12.10-abcd",
    )
    assert json.loads(au[4]) == {"detector": "text", "artifact_uri": uri}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_register.py -q`
Expected: FAIL — `error: unrecognized arguments: --actor owner`.

- [ ] **Step 3: Implement**

In `ml/moderation_ml/export/register.py` add `import uuid`, add the argument `p.add_argument("--actor", default="cli", help="who registers (written to audit_log)")` after `--uri`, and inside the existing `with eng.begin() as c:` block, after the `INSERT INTO model_versions` execute, add:

```python
        # spec 09: every model_versions state change is audited (registration included).
        c.execute(
            text(
                "INSERT INTO audit_log (id, actor_id, action, subject, detail) "
                "VALUES (:id, :a, 'model.registered', :v, :d)"
            ),
            {
                "id": f"aud_{uuid.uuid4().hex}",
                "a": a.actor,
                "v": version,
                "d": json.dumps({"detector": a.detector, "artifact_uri": a.uri}),
            },
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_register.py tests/test_export_smoke.py -q`
Expected: PASS. Then `make ml-test` — PASS.

- [ ] **Step 5: Commit**

```bash
git add ml/moderation_ml/export/register.py ml/tests/test_register.py
git commit -m "feat(ml): register.py records model.registered in the audit log"
```

### Task 11: `export_review.py`

**Files:**
- Create: `ml/moderation_ml/data/export_review.py`, `ml/tests/test_export_review.py`
- Modify: `docs/spec/09-review-governance.md`

**Interfaces:**
- Consumes: `Record`, `read_jsonl`, `write_jsonl`, `LANGS` (`moderation_ml/schema.py`); `dedupe_key` (`moderation_ml/normalize.py`); `write_manifest` (`moderation_ml/data/split.py`); tables `review_items`, `requests`, `api_keys`.
- Produces: `OVERTURN_WEIGHT = 2.0`; `record_weight(r: Record) -> float`; `heldout_keys(processed: Path) -> set[str]`; `rows_to_records(rows: list[dict], exclude_keys: set[str]) -> tuple[list[Record], dict[str, int]]`; CLI `python -m moderation_ml.data.export_review [--out data/processed] [--manifests ml/data/manifests] [--date YYYY-MM-DD]` writing `review_<date>.jsonl` and `review_<date>.sha256`.

- [ ] **Step 1: Write the failing tests**

`ml/tests/test_export_review.py`:

```python
from sqlalchemy import create_engine, text

from moderation_ml.data import export_review as er
from moderation_ml.schema import Record, read_jsonl, write_jsonl


def _row(rid, txt, lang="en", status="agreed", label="neutral", targets=None):
    return {
        "request_id": rid,
        "input_text": txt,
        "language_detected": lang,
        "status": status,
        "final_label": label,
        "final_target_groups": targets,
    }


def test_rows_to_records():
    rows = [
        _row("req_1", "tum pagal ho", "ur-Latn", "overturned", "harassment", "[]"),
        _row("req_2", "hello there"),
        _row("req_3", "x", "und"),
        _row("req_4", "HELLO   there"),
        _row("req_5", "in the test set"),
        _row("req_6", "   "),
    ]
    recs, skipped = er.rows_to_records(rows, exclude_keys={"in the test set"})
    assert [r.id for r in recs] == ["review:req_1", "review:req_2"]
    assert recs[0].dataset == "review" and recs[0].split == "train"
    assert recs[0].source_label == "overturned" and recs[0].label == "harassment"
    assert skipped == {"language": 1, "empty": 1, "overlap": 1, "duplicate": 1}
    assert [er.record_weight(r) for r in recs] == [2.0, 1.0]
    other = Record(id="d:1", dataset="davidson", text="t", language="en", label="hate")
    assert er.record_weight(other) == 1.0


DDL = [
    "CREATE TABLE api_keys (id TEXT PRIMARY KEY, store_inputs BOOLEAN NOT NULL)",
    "CREATE TABLE requests (id TEXT PRIMARY KEY, api_key_id TEXT, endpoint TEXT, "
    "input_text TEXT, language_detected TEXT)",
    "CREATE TABLE review_items (id TEXT PRIMARY KEY, request_id TEXT, status TEXT, "
    "final_label TEXT, final_target_groups JSON, reviewed_at TIMESTAMP)",
    "INSERT INTO api_keys VALUES ('key_a', 1), ('key_b', 0)",
    "INSERT INTO requests VALUES ('req_1', 'key_a', 'text', 'they are vermin', 'en'), "
    "('req_2', 'key_b', 'text', 'private text', 'en'), "
    "('req_3', 'key_a', 'text', 'still pending', 'en'), "
    "('req_4', 'key_a', 'image', 'meme words', 'en')",
    "INSERT INTO review_items VALUES "
    "('rev_1', 'req_1', 'overturned', 'hate', '[\"ethnicity\"]', '2026-12-09 10:00:00'), "
    "('rev_2', 'req_2', 'agreed', 'neutral', '[]', '2026-12-09 10:00:00'), "
    "('rev_3', 'req_3', 'pending', NULL, NULL, NULL), "
    "('rev_4', 'req_4', 'agreed', 'hate', '[]', '2026-12-09 10:00:00')",
]


def test_export_is_incremental(tmp_path, monkeypatch, capsys):
    url = f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}"
    with create_engine(url).begin() as c:
        for stmt in DDL:
            c.execute(text(stmt))
    out, man = tmp_path / "processed", tmp_path / "manifests"
    write_jsonl(
        out / "davidson.jsonl",
        [Record(id="d:1", dataset="davidson", text="a dev text", language="en", label="hate", split="dev")],
    )
    monkeypatch.setenv("DATABASE_URL", url)
    er.main(["--out", str(out), "--manifests", str(man), "--date", "2026-12-10"])
    recs = read_jsonl(out / "review_2026-12-10.jsonl")
    assert [(r.id, r.label, r.target_groups) for r in recs] == [
        ("review:req_1", "hate", ["ethnicity"])
    ]
    assert (man / "review_2026-12-10.sha256").exists()
    capsys.readouterr()
    er.main(["--out", str(out), "--manifests", str(man), "--date", "2026-12-11"])
    assert "nothing new" in capsys.readouterr().out
    assert not (out / "review_2026-12-11.jsonl").exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_export_review.py -q`
Expected: FAIL — `ImportError: cannot import name 'export_review'`.

- [ ] **Step 3: Implement**

`ml/moderation_ml/data/export_review.py`:

```python
"""Export human-reviewed items as training records (spec 09, Retraining loop).

Reads review_items joined with requests from DATABASE_URL and writes the items not exported
before to data/processed/review_<date>.jsonl (git-ignored) plus a committed manifest. Only text
requests from keys with store_inputs=true, in en/ur/ur-Latn, are exported.
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine, text

from moderation_ml.data.split import write_manifest
from moderation_ml.normalize import dedupe_key
from moderation_ml.schema import LANGS, Record, read_jsonl, write_jsonl

OVERTURN_WEIGHT = 2.0
RETRAIN_MIN = 300  # spec 09: retrain when >= 300 new reviewed items exist

QUERY = """
SELECT r.id AS request_id, r.input_text, r.language_detected, ri.status, ri.final_label,
       ri.final_target_groups
FROM review_items ri
JOIN requests r ON r.id = ri.request_id
JOIN api_keys k ON k.id = r.api_key_id
WHERE ri.status IN ('agreed', 'overturned')
  AND r.endpoint = 'text'
  AND r.input_text IS NOT NULL
  AND k.store_inputs = :yes
ORDER BY ri.reviewed_at, r.id
"""


def record_weight(r: Record) -> float:
    """Training weight: overturned review items count double (spec 09)."""
    return OVERTURN_WEIGHT if r.dataset == "review" and r.source_label == "overturned" else 1.0


def heldout_keys(processed: Path) -> set[str]:
    """Dedupe keys of every dev/test record, so reviewed texts never leak into evaluation."""
    keys: set[str] = set()
    for f in sorted(processed.glob("*.jsonl")):
        if f.name.startswith("review_"):
            continue
        keys |= {dedupe_key(r.text) for r in read_jsonl(f) if r.split in ("dev", "test")}
    return keys


def rows_to_records(rows: list[dict], exclude_keys: set[str]) -> tuple[list[Record], dict[str, int]]:
    out: list[Record] = []
    skipped = {"language": 0, "empty": 0, "overlap": 0, "duplicate": 0}
    seen: set[str] = set()
    for row in rows:
        if row["language_detected"] not in LANGS:
            skipped["language"] += 1
            continue
        body = (row["input_text"] or "").strip()
        if not body:
            skipped["empty"] += 1
            continue
        key = dedupe_key(body)
        if key in exclude_keys:
            skipped["overlap"] += 1
            continue
        if key in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(key)
        targets = row["final_target_groups"]
        if isinstance(targets, str):  # SQLite returns JSON as text; Postgres returns a list
            targets = json.loads(targets)
        out.append(
            Record(
                id=f"review:{row['request_id']}",
                dataset="review",
                text=body,
                language=row["language_detected"],
                label=row["final_label"],
                target_groups=list(targets or []),
                # DECISION: reviewed items only ever train; dev/test stay the fixed benchmark.
                split="train",
                source_label=row["status"],
            )
        )
    return out, skipped


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--manifests", type=Path, default=Path("ml/data/manifests"))
    p.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    a = p.parse_args(argv)
    target = a.out / f"review_{a.date}.jsonl"
    if target.exists():
        sys.exit(f"{target} already exists; one export per day")
    previous = [r for f in sorted(a.out.glob("review_*.jsonl")) for r in read_jsonl(f)]
    done = {r.id for r in previous}
    exclude = heldout_keys(a.out) | {dedupe_key(r.text) for r in previous}
    eng = create_engine(os.environ["DATABASE_URL"])
    with eng.connect() as c:
        rows = [dict(m) for m in c.execute(text(QUERY), {"yes": True}).mappings()]
    # DECISION: incremental — items already exported are skipped, so the purge of old inputs
    # never shrinks the training data and no item is counted twice.
    rows = [r for r in rows if f"review:{r['request_id']}" not in done]
    recs, skipped = rows_to_records(rows, exclude)
    overturned = sum(r.source_label == "overturned" for r in recs)
    print(json.dumps({"new": len(recs), "overturned": overturned, "skipped": skipped}))
    if not recs:
        print("nothing new to export")
        return
    if len(recs) < RETRAIN_MIN:
        print(f"note: spec 09 retrains at >= {RETRAIN_MIN} new reviewed items; this export has {len(recs)}")
    write_jsonl(target, recs)
    digest = write_manifest(a.manifests / f"review_{a.date}.sha256", recs)
    print("wrote", target, digest)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_export_review.py -q`
Expected: PASS. Then `make ml-test` — PASS.

- [ ] **Step 5: Spec 09**

Under "Retraining loop" in `docs/spec/09-review-governance.md` add:

```markdown
<!-- added during Phase 3 -->
Actual path: `ml/moderation_ml/data/export_review.py` (`python -m moderation_ml.data.export_review`, needs `DATABASE_URL`). Each run exports only items not in an earlier `review_*.jsonl`, text requests only, languages `en|ur|ur-Latn`, skipping texts that duplicate a dev/test record; every record has `split = "train"` and `source_label` = review status, from which `finetune_xlmr.py` derives the 2.0 weight for overturned items. The manifest `ml/data/manifests/review_<date>.sha256` is committed (ids, labels and splits only). Export within 30 days of review: the purge removes inputs after that.
```

- [ ] **Step 6: Commit**

```bash
git add ml/moderation_ml/data/export_review.py ml/tests/test_export_review.py docs/spec/09-review-governance.md
git commit -m "feat(ml): incremental export of reviewed items for retraining"
```

### Task 12: Weight overturned review items in training

**Files:**
- Create: `ml/tests/test_review_weight.py`
- Modify: `ml/moderation_ml/train/finetune_xlmr.py`

**Interfaces:**
- Consumes: `record_weight` (Task 11).
- Produces: `weighted_ce(logits, labels, class_w, sample_w) -> torch.Tensor` (equals `nn.CrossEntropyLoss(weight=class_w)` when every sample weight is 1); `RecDataset.__getitem__` returns a `"weight"` key; `collate` returns `enc["weight"]` (float tensor).

- [ ] **Step 1: Write the failing test**

`ml/tests/test_review_weight.py`:

```python
import torch
from torch import nn

from moderation_ml.schema import Record
from moderation_ml.train import finetune_xlmr as ft


class FakeTok:
    def __call__(self, text, truncation=True, max_length=256):
        return {"input_ids": [0, 5, 2], "attention_mask": [1, 1, 1]}


def _rec(i, dataset="review", source="overturned"):
    return Record(
        id=f"r{i}", dataset=dataset, text=f"text {i}", language="en", label="hate",
        split="train", source_label=source,
    )


def test_weighted_ce_matches_plain_ce_with_unit_weights():
    torch.manual_seed(0)
    logits, labels = torch.randn(6, 4), torch.tensor([0, 1, 2, 3, 0, 1])
    class_w = torch.tensor([1.5, 0.5, 1.0, 1.0])
    expected = nn.CrossEntropyLoss(weight=class_w)(logits, labels)
    got = ft.weighted_ce(logits, labels, class_w, torch.ones(6))
    assert torch.allclose(got, expected)


def test_weight_two_counts_like_a_duplicate():
    torch.manual_seed(1)
    logits, labels = torch.randn(2, 4), torch.tensor([0, 3])
    class_w = torch.ones(4)
    doubled = ft.weighted_ce(logits, labels, class_w, torch.tensor([2.0, 1.0]))
    dup = nn.CrossEntropyLoss(weight=class_w)(logits[[0, 0, 1]], labels[[0, 0, 1]])
    assert torch.allclose(doubled, dup)


def test_dataset_items_carry_weights():
    ds = ft.RecDataset([_rec(0), _rec(1, source="agreed"), _rec(2, "davidson", "")], FakeTok(), 32)
    assert [ds[i]["weight"] for i in range(3)] == [2.0, 1.0, 1.0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_review_weight.py -q`
Expected: FAIL — `AttributeError: module ... has no attribute 'weighted_ce'`.

- [ ] **Step 3: Implement**

In `ml/moderation_ml/train/finetune_xlmr.py` (keep every Phase 2 change; add only the marked lines):

1. Import: `from moderation_ml.data.export_review import record_weight`.
2. Add after `class_weights`:

```python
def weighted_ce(logits, labels, class_w, sample_w):
    """Class-weighted cross-entropy with per-sample weights (spec 09: overturned items x2).

    Normalised like nn.CrossEntropyLoss(weight=class_w), so unit sample weights change nothing.
    """
    per = nn.functional.cross_entropy(logits, labels, weight=class_w, reduction="none")
    return (per * sample_w).sum() / (class_w[labels] * sample_w).sum()
```

3. In `RecDataset.__getitem__`, add one key to the returned dict: `"weight": record_weight(r),`.
4. In `collate`'s inner `_c`, add: `enc["weight"] = torch.tensor([b["weight"] for b in batch], dtype=torch.float)`.
5. In `train()`, replace `ce = nn.CrossEntropyLoss(weight=class_weights(tr).to(a.device))` with `class_w = class_weights(tr).to(a.device)`, and in the loop replace `loss = ce(logits.float(), b["label"].to(a.device))` with:

```python
                loss = weighted_ce(
                    logits.float(), b["label"].to(a.device), class_w, b["weight"].to(a.device)
                )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd ml && .venv/Scripts/python -m pytest tests/test_review_weight.py tests/test_finetune_smoke.py -q`
Expected: PASS (the Phase 2 tests `tests/test_finetune_augment.py`, if present, still pass: run `make ml-test`).

- [ ] **Step 5: Commit**

```bash
git add ml/moderation_ml/train/finetune_xlmr.py ml/tests/test_review_weight.py
git commit -m "feat(ml): weight overturned review items 2x in fine-tuning"
```

---

## Track E — Console

### Task 13: Role-aware navigation and the `/review` page

**Files:**
- Create: `apps/console/src/lib/roles.ts`, `apps/console/src/lib/roles.test.ts`, `apps/console/src/lib/review.ts`, `apps/console/src/lib/review.test.ts`, `apps/console/src/lib/use-me.ts`, `apps/console/src/components/role-gate.tsx`, `apps/console/src/components/role-links.tsx`, `apps/console/src/components/review-queue.tsx`, `apps/console/src/app/review/page.tsx`, `apps/console/e2e/seed_governance.py`, `apps/console/e2e/review.spec.ts`
- Modify: `apps/console/src/lib/types.ts`, `apps/console/src/lib/api.ts`, `apps/console/src/app/layout.tsx`, `apps/console/playwright.config.ts`, `docs/spec/10-developer-console.md`

**Interfaces:**
- Consumes: `GET /v1/me` (Task 2), `/v1/review/*` (Task 4) with the field names defined there.
- Produces: types `Role`, `Me`, `ReviewAction`, `ReviewItem`, `ReviewStats`, `ModelStatus`, `ModelVersion`, `ShadowReport`; `hasRole(role: string | null | undefined, needed: Role): boolean`; `LABELS`, `TARGET_GROUPS`, `decisionBody(action, label?, targets?, note?)`, `formatKappa(kappa, n)`, `retrainProgress(stats)`; hook `useMe(token)`; components `RoleGate`, `RoleLinks`, `ReviewQueue`; `Problem.reasons?: string[]`; e2e seed user `u_review` (role `admin`) and model rows `text-stub-0.0.1` (active) and `text-stub-0.0.2` (candidate).

- [ ] **Step 1: Types**

Append to `apps/console/src/lib/types.ts`:

```ts
export type Role = "developer" | "reviewer" | "admin";

export type Me = { id: string; email: string; role: Role };

export type ReviewAction = "agree" | "overturn" | "skip";

export type ReviewItem = {
  id: string;
  request_id: string;
  reason: string;
  status: string;
  stage: "first" | "second";
  created_at: string | null;
  endpoint: string;
  model_version: string;
  language_detected: string;
  input_text: string | null;
  decision: Decision;
  explanation: Explanation;
  feedback: { correct_label: string; correct_target_groups: string[] | null; note: string | null } | null;
};

export type ReviewStats = {
  pending: number;
  awaiting_second: number;
  agreed: number;
  overturned: number;
  skipped: number;
  reviewed_since_last_model: number;
  retrain_threshold: number;
  kappa: number | null;
  kappa_n: number;
};

export type ModelStatus = "candidate" | "shadow" | "active" | "retired";

export type ModelVersion = {
  id: string;
  detector: string;
  version: string;
  artifact_uri: string;
  status: ModelStatus;
  metrics: Record<string, unknown>;
  training_data_hash: string;
  created_at: string | null;
  activated_at: string | null;
  retired_at: string | null;
};

export type ShadowReport = {
  version: string;
  detector: string;
  status: ModelStatus;
  n_predictions: number;
  agreement: number | null;
  label_distribution: { shadow: Record<string, number>; active: Record<string, number> };
  latency_ms: Record<"shadow_model_p50" | "shadow_model_p95" | "active_request_p50" | "active_request_p95", number | null>;
  review: { n: number; shadow_accuracy: number | null; active_accuracy: number | null };
  min_predictions: number;
  min_agreement: number;
};
```

In `apps/console/src/lib/api.ts` add `reasons?: string[];` to the `Problem` type (after `errors?: unknown[];`).

- [ ] **Step 2: Write the failing unit tests**

`apps/console/src/lib/roles.test.ts`:

```ts
import { expect, it } from "vitest";
import { hasRole } from "./roles";

it("ranks admin above reviewer above developer", () => {
  expect(hasRole("admin", "reviewer")).toBe(true);
  expect(hasRole("reviewer", "reviewer")).toBe(true);
  expect(hasRole("developer", "reviewer")).toBe(false);
  expect(hasRole("reviewer", "admin")).toBe(false);
  expect(hasRole(undefined, "developer")).toBe(false);
  expect(hasRole("superuser", "developer")).toBe(false);
});
```

`apps/console/src/lib/review.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { decisionBody, formatKappa, retrainProgress } from "./review";
import type { ReviewStats } from "./types";

describe("decisionBody", () => {
  it("sends only the action for agree and skip", () => {
    expect(decisionBody("agree")).toEqual({ action: "agree" });
    expect(decisionBody("skip", "hate", ["religion"], "  ")).toEqual({ action: "skip" });
  });
  it("requires a label to overturn", () => {
    expect(() => decisionBody("overturn")).toThrow("Choose a label");
  });
  it("keeps target groups only for hate and trims the note", () => {
    expect(decisionBody("overturn", "neutral", ["religion"], " sarcasm ")).toEqual({
      action: "overturn",
      label: "neutral",
      target_groups: [],
      note: "sarcasm",
    });
    expect(decisionBody("overturn", "hate", ["religion"])).toEqual({
      action: "overturn",
      label: "hate",
      target_groups: ["religion"],
    });
  });
});

it("formats kappa", () => {
  expect(formatKappa(null, 0)).toBe("κ not available yet (0 double-reviewed)");
  expect(formatKappa(0.6234, 31)).toBe("κ 0.62 (n = 31)");
});

it("reports retrain progress", () => {
  const s = { reviewed_since_last_model: 120, retrain_threshold: 300 } as ReviewStats;
  expect(retrainProgress(s)).toEqual({ text: "120 / 300 reviewed since the last model", ready: false });
  expect(retrainProgress({ ...s, reviewed_since_last_model: 300 }).ready).toBe(true);
});
```

Run: `cd apps/console && npx vitest run src/lib/roles.test.ts src/lib/review.test.ts`
Expected: FAIL — "Failed to resolve import ./roles" / "./review".

- [ ] **Step 3: Implement the helpers**

`apps/console/src/lib/roles.ts`:

```ts
import type { Role } from "./types";

const RANK: Record<Role, number> = { developer: 0, reviewer: 1, admin: 2 };

/** Mirrors the API: admin can do everything a reviewer can. */
export function hasRole(role: string | null | undefined, needed: Role): boolean {
  return role != null && role in RANK && RANK[role as Role] >= RANK[needed];
}
```

`apps/console/src/lib/review.ts`:

```ts
import type { ReviewAction, ReviewStats } from "./types";

export const LABELS = ["hate", "offensive", "harassment", "neutral"] as const;
export const TARGET_GROUPS = [
  "religion",
  "ethnicity",
  "nationality",
  "gender",
  "sexual_orientation",
  "disability",
  "caste",
  "political",
  "other",
] as const;

export type DecisionBody = {
  action: ReviewAction;
  label?: string;
  target_groups?: string[];
  note?: string;
};

/** Body for POST /v1/review/{id}/decision. Target groups only accompany hate (spec 02). */
export function decisionBody(
  action: ReviewAction,
  label?: string,
  targets: string[] = [],
  note = "",
): DecisionBody {
  if (action === "skip") return { action };
  if (action === "overturn" && !label) throw new Error("Choose a label to overturn");
  const body: DecisionBody = { action };
  if (action === "overturn") {
    body.label = label;
    body.target_groups = label === "hate" ? targets : [];
  }
  if (note.trim()) body.note = note.trim();
  return body;
}

export function formatKappa(kappa: number | null, n: number): string {
  return kappa === null ? `κ not available yet (${n} double-reviewed)` : `κ ${kappa.toFixed(2)} (n = ${n})`;
}

export function retrainProgress(s: ReviewStats): { text: string; ready: boolean } {
  return {
    text: `${s.reviewed_since_last_model} / ${s.retrain_threshold} reviewed since the last model`,
    ready: s.reviewed_since_last_model >= s.retrain_threshold,
  };
}
```

Run: `cd apps/console && npx vitest run src/lib/roles.test.ts src/lib/review.test.ts`
Expected: PASS.

- [ ] **Step 4: `useMe`, `RoleGate`, `RoleLinks`**

`apps/console/src/lib/use-me.ts`:

```ts
"use client";

import { useEffect, useState } from "react";
import { apiFetch } from "./api";
import type { Me } from "./types";

/** The signed-in console user's id, email and role from GET /v1/me. */
export function useMe(token: string | null): { me: Me | null; loading: boolean } {
  const [result, setResult] = useState<{ token: string; me: Me | null } | null>(null);
  useEffect(() => {
    if (!token) return;
    let alive = true;
    apiFetch<Me>("/v1/me", {}, token)
      .then((me) => alive && setResult({ token, me }))
      .catch(() => alive && setResult({ token, me: null }));
    return () => {
      alive = false;
    };
  }, [token]);
  if (!token) return { me: null, loading: false };
  if (!result || result.token !== token) return { me: null, loading: true };
  return { me: result.me, loading: false };
}
```

`apps/console/src/components/role-gate.tsx`:

```tsx
"use client";

import { hasRole } from "@/lib/roles";
import type { Role } from "@/lib/types";
import { useMe } from "@/lib/use-me";

export function RoleGate({ token, role, children }: { token: string; role: Role; children: React.ReactNode }) {
  const { me, loading } = useMe(token);
  if (loading) return <p className="text-sm text-muted-foreground">Loading…</p>;
  if (!hasRole(me?.role, role))
    return (
      <div className="space-y-2 text-sm">
        <p>This page needs the {role} role.</p>
        <p className="text-muted-foreground">
          An admin grants it with{" "}
          <code className="font-mono">
            python -m moderation_api.cli set-role --id {me?.id ?? "<your user id>"} --role {role}
          </code>
        </p>
      </div>
    );
  return <>{children}</>;
}
```

`apps/console/src/components/role-links.tsx`:

```tsx
"use client";

import Link from "next/link";
import { hasRole } from "@/lib/roles";
import { useSession } from "@/lib/supabase";
import { useMe } from "@/lib/use-me";

const LINK = "text-muted-foreground hover:text-foreground";

export function RoleLinks() {
  const { token } = useSession();
  const { me } = useMe(token);
  return (
    <>
      {hasRole(me?.role, "reviewer") && (
        <Link href="/review" className={LINK}>
          Review
        </Link>
      )}
      {hasRole(me?.role, "admin") && (
        <Link href="/admin/models" className={LINK}>
          Models
        </Link>
      )}
    </>
  );
}
```

In `apps/console/src/app/layout.tsx` import `{ RoleLinks } from "@/components/role-links"` and render `<RoleLinks />` directly after the `NAV.map(...)` block (before `<AccountMenu />`).

- [ ] **Step 5: The queue component and page**

`apps/console/src/components/review-queue.tsx`:

```tsx
"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import { DecisionCard } from "@/components/decision-card";
import { HighlightedText } from "@/components/highlighted-text";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ApiProblem, apiFetch } from "@/lib/api";
import {
  type DecisionBody,
  LABELS,
  TARGET_GROUPS,
  decisionBody,
  formatKappa,
  retrainProgress,
} from "@/lib/review";
import type { ReviewAction, ReviewItem, ReviewStats } from "@/lib/types";

type Loaded = { items: ReviewItem[]; stats: ReviewStats };

function errorText(err: unknown): string {
  return err instanceof ApiProblem ? err.problem.detail || err.message : String(err);
}

export function ReviewQueue({ token }: { token: string }) {
  const [data, setData] = useState<Loaded | null>(null);
  const [version, setVersion] = useState(0);
  const [overturn, setOverturn] = useState(false);
  const [label, setLabel] = useState<string>("neutral");
  const [targets, setTargets] = useState<string[]>([]);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let alive = true;
    Promise.all([
      apiFetch<{ items: ReviewItem[] }>("/v1/review/queue?limit=20", {}, token),
      apiFetch<ReviewStats>("/v1/review/stats", {}, token),
    ])
      .then(([q, stats]) => alive && setData({ items: q.items, stats }))
      .catch((err) => toast.error(errorText(err)));
    return () => {
      alive = false;
    };
  }, [token, version]);

  const item = data?.items[0];

  function startOverturn() {
    setLabel(item?.feedback?.correct_label ?? "neutral");
    setTargets(item?.feedback?.correct_target_groups ?? []);
    setOverturn(true);
  }

  async function submit(action: ReviewAction) {
    if (!item) return;
    let body: DecisionBody;
    try {
      body = decisionBody(action, action === "overturn" ? label : undefined, targets, note);
    } catch (e) {
      toast.error((e as Error).message);
      return;
    }
    setBusy(true);
    try {
      await apiFetch(`/v1/review/${item.id}/decision`, { method: "POST", body: JSON.stringify(body) }, token);
      toast.success("Saved");
      setOverturn(false);
      setTargets([]);
      setNote("");
      setVersion((v) => v + 1);
    } catch (err) {
      toast.error(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  if (!data) return <p className="text-sm text-muted-foreground">Loading…</p>;
  const progress = retrainProgress(data.stats);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h1 className="text-xl font-semibold">Review queue</h1>
        <div className="flex flex-wrap gap-4 text-sm text-muted-foreground" data-testid="review-stats">
          <span>{data.stats.pending} pending</span>
          <span>{formatKappa(data.stats.kappa, data.stats.kappa_n)}</span>
          <span className={progress.ready ? "font-medium text-foreground" : ""}>{progress.text}</span>
        </div>
      </div>
      {!item ? (
        <p className="text-sm text-muted-foreground">Queue is empty.</p>
      ) : (
        <div className="space-y-4" data-testid="review-item" data-item-id={item.id}>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <Badge variant="outline">{item.reason}</Badge>
            {item.stage === "second" && <Badge variant="secondary">second review</Badge>}
            <Badge variant="outline">{item.endpoint}</Badge>
            <Badge variant="outline">{item.language_detected}</Badge>
            <span className="font-mono text-muted-foreground">{item.model_version}</span>
          </div>
          <div data-testid="review-input">
            {item.input_text === null ? (
              <p className="text-sm italic text-muted-foreground">
                Input not stored (the key does not store inputs, or the input was deleted or purged).
              </p>
            ) : (
              <HighlightedText text={item.input_text} spans={item.explanation.spans} />
            )}
          </div>
          <DecisionCard decision={item.decision} />
          {item.feedback && (
            <p className="rounded-md border p-3 text-sm">
              Developer says <strong>{item.feedback.correct_label}</strong>
              {item.feedback.note ? `: “${item.feedback.note}”` : ""}
            </p>
          )}
          {!overturn ? (
            <div className="flex gap-2">
              <Button disabled={busy} onClick={() => submit("agree")}>
                Agree
              </Button>
              <Button disabled={busy} variant="outline" onClick={startOverturn}>
                Overturn
              </Button>
              <Button disabled={busy} variant="ghost" onClick={() => submit("skip")}>
                Skip
              </Button>
            </div>
          ) : (
            <form
              className="space-y-3 rounded-md border p-3"
              onSubmit={(e) => {
                e.preventDefault();
                submit("overturn");
              }}
            >
              <div className="space-y-1">
                <Label htmlFor="rv-label">Correct label</Label>
                <select
                  id="rv-label"
                  className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                  value={label}
                  onChange={(e) => setLabel(e.target.value)}
                >
                  {LABELS.map((l) => (
                    <option key={l}>{l}</option>
                  ))}
                </select>
              </div>
              {label === "hate" && (
                <fieldset className="space-y-1">
                  <legend className="text-sm font-medium">Target groups</legend>
                  <div className="flex flex-wrap gap-3">
                    {TARGET_GROUPS.map((g) => (
                      <label key={g} className="flex items-center gap-1 text-sm">
                        <input
                          type="checkbox"
                          checked={targets.includes(g)}
                          onChange={(e) =>
                            setTargets((t) => (e.target.checked ? [...t, g] : t.filter((x) => x !== g)))
                          }
                        />
                        {g}
                      </label>
                    ))}
                  </div>
                </fieldset>
              )}
              <div className="space-y-1">
                <Label htmlFor="rv-note">Note (optional)</Label>
                <Textarea id="rv-note" maxLength={500} value={note} onChange={(e) => setNote(e.target.value)} />
              </div>
              <div className="flex gap-2">
                <Button type="submit" disabled={busy}>
                  Submit overturn
                </Button>
                <Button type="button" variant="ghost" onClick={() => setOverturn(false)}>
                  Cancel
                </Button>
              </div>
            </form>
          )}
        </div>
      )}
    </div>
  );
}
```

`apps/console/src/app/review/page.tsx`:

```tsx
"use client";

import { RequireSession } from "@/components/require-session";
import { ReviewQueue } from "@/components/review-queue";
import { RoleGate } from "@/components/role-gate";

export default function ReviewPage() {
  return (
    <RequireSession>
      {(token) => (
        <RoleGate token={token} role="reviewer">
          <ReviewQueue token={token} />
        </RoleGate>
      )}
    </RequireSession>
  );
}
```

- [ ] **Step 6: E2E seed and test**

`apps/console/e2e/seed_governance.py`:

```python
"""Seed the throwaway Playwright database: an admin reviewer and two text model versions.

Run by playwright.config.ts from apps/api after `alembic upgrade head` (DATABASE_URL points at
the per-run SQLite file).
"""

from moderation_api.db.models import ModelVersion, User
from moderation_api.db.session import make_engine, make_session_factory
from moderation_api.settings import get_settings

with make_session_factory(make_engine(get_settings().database_url))() as db:
    db.merge(User(id="u_review", email="u_review@example.com", role="admin"))
    for mv_id, version, status in (
        ("mv_e2e_active", "text-stub-0.0.1", "active"),
        ("mv_e2e_candidate", "text-stub-0.0.2", "candidate"),
    ):
        db.merge(
            ModelVersion(
                id=mv_id,
                detector="text",
                version=version,
                artifact_uri=f"stub://{version}",
                metrics={"overall": {"macro_f1": 0.5}},
                training_data_hash="",
                status=status,
            )
        )
    db.commit()
print("seeded e2e governance data")
```

In `apps/console/playwright.config.ts` change the API `command` to:

```ts
      command: `"${py}" -m alembic upgrade head && "${py}" ../console/e2e/seed_governance.py && "${py}" -m uvicorn moderation_api.main:app --port 8100`,
```

`apps/console/e2e/review.spec.ts`:

```ts
import { expect, test } from "@playwright/test";
import { signIn, testJwt } from "./session";

const API = "http://localhost:8100";

test("reviewer overturns a flagged item", async ({ page, request }) => {
  const jwt = { Authorization: `Bearer ${testJwt("u_review")}` };
  const key = (await (await request.post(`${API}/v1/keys`, { headers: jwt, data: { name: "review-e2e" } })).json()).key;
  const marker = `stubhate review-e2e ${Date.now()}`;
  const mod = await request.post(`${API}/v1/moderate/text`, {
    headers: { Authorization: `Bearer ${key}` },
    data: { text: marker },
  });
  expect(mod.ok()).toBeTruthy();

  await signIn(page, "/review", "u_review");
  await expect(page.getByTestId("review-stats")).toContainText("κ");
  const card = page.getByTestId("review-item");
  // Earlier specs (playground) also queue items; skip until ours is on top.
  for (let i = 0; i < 20; i++) {
    await expect(card).toBeVisible();
    if ((await page.getByTestId("review-input").textContent())?.includes(marker)) break;
    const id = await card.getAttribute("data-item-id");
    await page.getByRole("button", { name: "Skip" }).click();
    await expect(card).not.toHaveAttribute("data-item-id", id ?? "");
  }
  await expect(page.getByTestId("review-input")).toContainText(marker);
  await page.getByRole("button", { name: "Overturn" }).click();
  await page.getByLabel("Correct label").selectOption("neutral");
  await page.getByRole("button", { name: "Submit overturn" }).click();
  await expect(page.getByText("Saved")).toBeVisible();

  const stats = await (await request.get(`${API}/v1/review/stats`, { headers: jwt })).json();
  expect(stats.overturned).toBeGreaterThanOrEqual(1);
});
```

In `apps/console/e2e/session.ts`, `testJwt` is already exported; nothing to change.

- [ ] **Step 7: Run tests, typecheck, lint, e2e**

Run: `cd apps/console && npm test && npm run typecheck && npx eslint src && E2E_PYTHON=../api/.venv/Scripts/python npx playwright test e2e/review.spec.ts e2e/keys.spec.ts`
Expected: PASS (Vitest, tsc, ESLint clean; both Playwright specs pass).

- [ ] **Step 8: Spec 10**

In `docs/spec/10-developer-console.md`, under the Pages table add:

```markdown
<!-- added during Phase 3 -->
The header shows "Review" for reviewers and admins and "Models" for admins, from `GET /v1/me`. `/review` shows one item at a time (input with highlighted spans, model decision, the developer's correction for feedback items, a "second review" badge), a stats line (pending, κ with n, "reviewed since the last model / 300"), and Agree / Overturn (label, target groups for hate, note) / Skip. Users without the role see how an admin grants it.
```

- [ ] **Step 9: Commit**

```bash
git add apps/console/src/lib/types.ts apps/console/src/lib/api.ts apps/console/src/lib/roles.ts apps/console/src/lib/roles.test.ts apps/console/src/lib/review.ts apps/console/src/lib/review.test.ts apps/console/src/lib/use-me.ts apps/console/src/components/role-gate.tsx apps/console/src/components/role-links.tsx apps/console/src/components/review-queue.tsx apps/console/src/app/review/page.tsx apps/console/src/app/layout.tsx apps/console/e2e/seed_governance.py apps/console/e2e/review.spec.ts apps/console/playwright.config.ts docs/spec/10-developer-console.md
git commit -m "feat(console): role-aware navigation and the /review queue page"
```

### Task 14: `/admin/models` and the shadow report page

**Files:**
- Create: `apps/console/src/lib/models.ts`, `apps/console/src/lib/models.test.ts`, `apps/console/src/components/models-table.tsx`, `apps/console/src/components/shadow-report.tsx`, `apps/console/src/app/admin/models/page.tsx`, `apps/console/src/app/admin/models/[version]/page.tsx`, `apps/console/e2e/models.spec.ts`
- Modify: `docs/spec/10-developer-console.md`

**Interfaces:**
- Consumes: `/v1/models*` (Task 7); `RoleGate` (Task 13); `ModelVersion`, `ShadowReport`, `Problem.reasons` (Task 13); e2e seed rows (Task 13).
- Produces: `transitions(mv: ModelVersion, detectorHasActive: boolean): Transition[]` with `Transition = { to: "shadow" | "active" | "retired"; label: string }`; `pct(x: number | null): string`; `gates(r: ShadowReport): { predictions: boolean; agreement: boolean }`; `needsOverrideOnly(reasons: string[]): boolean`.

- [ ] **Step 1: Write the failing unit test**

`apps/console/src/lib/models.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { gates, needsOverrideOnly, pct, transitions } from "./models";
import type { ModelVersion, ShadowReport } from "./types";

const mv = (status: ModelVersion["status"], activated_at: string | null = null) =>
  ({ status, activated_at }) as ModelVersion;

describe("transitions mirror the API rules", () => {
  it("candidate", () => {
    expect(transitions(mv("candidate"), true).map((t) => t.to)).toEqual(["shadow", "retired"]);
    expect(transitions(mv("candidate"), false).map((t) => t.to)).toEqual(["shadow", "active", "retired"]);
  });
  it("shadow, active, retired", () => {
    expect(transitions(mv("shadow"), true).map((t) => t.to)).toEqual(["active", "retired"]);
    expect(transitions(mv("active"), true)).toEqual([]);
    expect(transitions(mv("retired"), true)).toEqual([]);
    expect(transitions(mv("retired", "2026-12-01T00:00:00Z"), true)).toEqual([
      { to: "active", label: "Roll back to this" },
    ]);
  });
});

it("formats percentages", () => {
  expect(pct(null)).toBe("—");
  expect(pct(0.8512)).toBe("85.1%");
});

it("evaluates the shadow gates", () => {
  const r = { n_predictions: 1000, agreement: 0.85, min_predictions: 1000, min_agreement: 0.85 } as ShadowReport;
  expect(gates(r)).toEqual({ predictions: true, agreement: true });
  expect(gates({ ...r, n_predictions: 999, agreement: null })).toEqual({ predictions: false, agreement: false });
});

it("detects a block that only needs an override note", () => {
  expect(needsOverrideOnly(["agreement with active 80.0% is below 85%; give an override note to proceed"])).toBe(true);
  expect(needsOverrideOnly(["0 shadow predictions; need at least 1000", "agreement … override note"])).toBe(false);
});
```

Run: `cd apps/console && npx vitest run src/lib/models.test.ts`
Expected: FAIL — "Failed to resolve import ./models".

- [ ] **Step 2: Implement the helpers**

`apps/console/src/lib/models.ts`:

```ts
import type { ModelVersion, ShadowReport } from "./types";

export type Transition = { to: "shadow" | "active" | "retired"; label: string };

/** Buttons to offer; the API (09 transitions table) has the final say. */
export function transitions(mv: ModelVersion, detectorHasActive: boolean): Transition[] {
  switch (mv.status) {
    case "candidate":
      return [
        { to: "shadow", label: "Start shadow" },
        ...(detectorHasActive ? [] : [{ to: "active" as const, label: "Activate" }]),
        { to: "retired", label: "Retire" },
      ];
    case "shadow":
      return [
        { to: "active", label: "Activate" },
        { to: "retired", label: "Retire" },
      ];
    case "retired":
      return mv.activated_at ? [{ to: "active", label: "Roll back to this" }] : [];
    default:
      return [];
  }
}

export function pct(x: number | null): string {
  return x === null ? "—" : `${(x * 100).toFixed(1)}%`;
}

export function gates(r: ShadowReport): { predictions: boolean; agreement: boolean } {
  return {
    predictions: r.n_predictions >= r.min_predictions,
    agreement: r.agreement !== null && r.agreement >= r.min_agreement,
  };
}

/** True when the only blocking reason is low agreement, which an override note can lift. */
export function needsOverrideOnly(reasons: string[]): boolean {
  return reasons.length === 1 && reasons[0].includes("override note");
}
```

Run: `cd apps/console && npx vitest run src/lib/models.test.ts`
Expected: PASS.

- [ ] **Step 3: Components and pages**

`apps/console/src/components/models-table.tsx`:

```tsx
"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { ApiProblem, apiFetch } from "@/lib/api";
import { type Transition, needsOverrideOnly, transitions } from "@/lib/models";
import type { ModelVersion } from "@/lib/types";

const STATUS_VARIANT = {
  active: "default",
  shadow: "secondary",
  candidate: "outline",
  retired: "outline",
} as const;

export function ModelsTable({ token }: { token: string }) {
  const [models, setModels] = useState<ModelVersion[] | null>(null);
  const [version, setVersion] = useState(0);

  useEffect(() => {
    let alive = true;
    apiFetch<ModelVersion[]>("/v1/models", {}, token)
      .then((m) => alive && setModels(m))
      .catch((err) => toast.error(err instanceof ApiProblem ? err.message : String(err)));
    return () => {
      alive = false;
    };
  }, [token, version]);

  async function promote(mv: ModelVersion, t: Transition, note?: string) {
    if (!note && !window.confirm(`Move ${mv.version} from ${mv.status} to ${t.to}?`)) return;
    try {
      await apiFetch(
        `/v1/models/${encodeURIComponent(mv.version)}/promote`,
        { method: "POST", body: JSON.stringify({ to: t.to, note: note ?? null }) },
        token,
      );
      toast.success(`${mv.version} is now ${t.to}`);
      setVersion((v) => v + 1);
    } catch (err) {
      if (err instanceof ApiProblem && err.problem.status === 409) {
        const reasons = err.problem.reasons ?? [err.problem.detail];
        if (!note && needsOverrideOnly(reasons)) {
          const given = window.prompt(`${reasons[0]}\n\nOverride note (written to the audit log):`);
          if (given?.trim()) await promote(mv, t, given.trim());
          return;
        }
        toast.error(reasons.join("\n"));
      } else {
        toast.error(err instanceof ApiProblem ? err.problem.detail || err.message : String(err));
      }
    }
  }

  if (models === null) return <p className="text-sm text-muted-foreground">Loading…</p>;
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold">Model versions</h1>
      {models.length === 0 ? (
        <p className="text-sm text-muted-foreground">
          No versions registered. Run <code className="font-mono">python -m moderation_ml.export.register</code>.
        </p>
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Version</TableHead>
              <TableHead>Detector</TableHead>
              <TableHead>Status</TableHead>
              <TableHead>Registered</TableHead>
              <TableHead>Activated</TableHead>
              <TableHead />
            </TableRow>
          </TableHeader>
          <TableBody>
            {models.map((mv) => {
              const hasActive = models.some((m) => m.detector === mv.detector && m.status === "active");
              return (
                <TableRow key={mv.id}>
                  <TableCell className="font-mono text-xs">
                    <Link href={`/admin/models/${encodeURIComponent(mv.version)}`} className="underline">
                      {mv.version}
                    </Link>
                  </TableCell>
                  <TableCell>{mv.detector}</TableCell>
                  <TableCell>
                    <Badge data-testid={`status-${mv.version}`} variant={STATUS_VARIANT[mv.status]}>
                      {mv.status}
                    </Badge>
                  </TableCell>
                  <TableCell>{mv.created_at?.slice(0, 10) ?? "—"}</TableCell>
                  <TableCell>{mv.activated_at?.slice(0, 10) ?? "—"}</TableCell>
                  <TableCell className="space-x-1 text-right">
                    {transitions(mv, hasActive).map((t) => (
                      <Button key={t.to} size="sm" variant="outline" onClick={() => promote(mv, t)}>
                        {t.label}
                      </Button>
                    ))}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      )}
    </div>
  );
}
```

`apps/console/src/components/shadow-report.tsx`:

```tsx
"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { ApiProblem, apiFetch } from "@/lib/api";
import { gates, pct } from "@/lib/models";
import { LABELS } from "@/lib/review";
import type { ShadowReport } from "@/lib/types";

export function ShadowReportView({ token, version }: { token: string; version: string }) {
  const [report, setReport] = useState<ShadowReport | null>(null);
  useEffect(() => {
    let alive = true;
    apiFetch<ShadowReport>(`/v1/models/${encodeURIComponent(version)}/shadow-report`, {}, token)
      .then((r) => alive && setReport(r))
      .catch((err) => toast.error(err instanceof ApiProblem ? err.problem.detail || err.message : String(err)));
    return () => {
      alive = false;
    };
  }, [token, version]);

  if (!report) return <p className="text-sm text-muted-foreground">Loading…</p>;
  const g = gates(report);
  const ms = (v: number | null) => (v === null ? "—" : `${v} ms`);
  return (
    <div className="space-y-6">
      <div>
        <Link href="/admin/models" className="text-sm underline">
          ← Model versions
        </Link>
        <h1 className="mt-2 font-mono text-lg font-semibold">{report.version}</h1>
        <p className="text-sm text-muted-foreground">
          {report.detector} · {report.status}
        </p>
      </div>
      <ul className="space-y-1 text-sm" data-testid="shadow-gates">
        <li>
          {g.predictions ? "✓" : "✗"} {report.n_predictions} shadow predictions (need {report.min_predictions})
        </li>
        <li>
          {g.agreement ? "✓" : "✗"} agreement with the live label {pct(report.agreement)} (need{" "}
          {pct(report.min_agreement)}, or an override note)
        </li>
        <li>
          Reviewed items in the window: {report.review.n} · shadow accuracy {pct(report.review.shadow_accuracy)} ·
          live accuracy {pct(report.review.active_accuracy)}
        </li>
      </ul>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Label</TableHead>
            <TableHead>Live share</TableHead>
            <TableHead>Shadow share</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {LABELS.map((l) => (
            <TableRow key={l}>
              <TableCell>{l}</TableCell>
              <TableCell>{pct(report.label_distribution.active[l] ?? 0)}</TableCell>
              <TableCell>{pct(report.label_distribution.shadow[l] ?? 0)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <p className="text-sm text-muted-foreground">
        Latency: shadow model p50 {ms(report.latency_ms.shadow_model_p50)}, p95 {ms(report.latency_ms.shadow_model_p95)};
        whole live request p50 {ms(report.latency_ms.active_request_p50)}, p95 {ms(report.latency_ms.active_request_p95)}.
      </p>
    </div>
  );
}
```

`apps/console/src/app/admin/models/page.tsx`:

```tsx
"use client";

import { ModelsTable } from "@/components/models-table";
import { RequireSession } from "@/components/require-session";
import { RoleGate } from "@/components/role-gate";

export default function ModelsPage() {
  return (
    <RequireSession>
      {(token) => (
        <RoleGate token={token} role="admin">
          <ModelsTable token={token} />
        </RoleGate>
      )}
    </RequireSession>
  );
}
```

`apps/console/src/app/admin/models/[version]/page.tsx`:

```tsx
"use client";

import { useParams } from "next/navigation";
import { Suspense } from "react";
import { RequireSession } from "@/components/require-session";
import { RoleGate } from "@/components/role-gate";
import { ShadowReportView } from "@/components/shadow-report";

// DECISION: a client page reading the segment with useParams (wrapped in Suspense, as the
// e2e session page does), so the route renders on demand without generateStaticParams.
function Report() {
  const { version } = useParams<{ version: string }>();
  return (
    <RequireSession>
      {(token) => (
        <RoleGate token={token} role="admin">
          <ShadowReportView token={token} version={decodeURIComponent(version)} />
        </RoleGate>
      )}
    </RequireSession>
  );
}

export default function ShadowReportPage() {
  return (
    <Suspense>
      <Report />
    </Suspense>
  );
}
```

- [ ] **Step 4: E2E**

`apps/console/e2e/models.spec.ts`:

```ts
import { expect, test } from "@playwright/test";
import { signIn } from "./session";

test("admin starts a shadow, reads the report and is blocked from activating", async ({ page }) => {
  page.on("dialog", (d) => d.accept());
  await signIn(page, "/admin/models", "u_review");
  const status = page.getByTestId("status-text-stub-0.0.2");
  await expect(status).toHaveText("candidate");
  const row = page.getByRole("row", { name: /text-stub-0\.0\.2/ });
  await row.getByRole("button", { name: "Start shadow" }).click();
  await expect(status).toHaveText("shadow");

  await row.getByRole("button", { name: "Activate" }).click();
  await expect(page.getByText("0 shadow predictions; need at least 1000")).toBeVisible();
  await expect(status).toHaveText("shadow");

  await page.getByRole("link", { name: "text-stub-0.0.2" }).click();
  await expect(page.getByTestId("shadow-gates")).toContainText("0 shadow predictions (need 1000)");
});
```

(The Playwright database is fresh per run, so the candidate always starts as `candidate`.)

- [ ] **Step 5: Run tests, typecheck, lint, e2e**

Run: `cd apps/console && npm test && npm run typecheck && npx eslint src && E2E_PYTHON=../api/.venv/Scripts/python npx playwright test`
Expected: PASS (all specs, including keys, playground, playground-image, usage, review, models).

- [ ] **Step 6: Spec 10**

In `docs/spec/10-developer-console.md` change the `/admin/models` row's purpose to "model versions, promote to shadow/active, roll back, retire; shadow report at `/admin/models/<version>` <!-- changed during Phase 3 -->". Under the Phase 3 note from Task 13 add: "Promotion buttons follow the transitions table in 09; a `409 promotion_blocked` shows its `reasons`; when low agreement is the only reason the console asks for an override note."

- [ ] **Step 7: Commit**

```bash
git add apps/console/src/lib/models.ts apps/console/src/lib/models.test.ts apps/console/src/components/models-table.tsx apps/console/src/components/shadow-report.tsx apps/console/src/app/admin/models/page.tsx "apps/console/src/app/admin/models/[version]/page.tsx" apps/console/e2e/models.spec.ts docs/spec/10-developer-console.md
git commit -m "feat(console): /admin/models with promotion and the shadow report page"
```

---

## Track F — Operations and the exit cycle

### Task 15: Replay tool, governance runbook, report skeleton

**Files:**
- Create: `apps/api/scripts/replay_texts.py`, `apps/api/tests/test_replay_texts.py`, `docs/phase-reports/phase3.md`
- Modify: `docs/deploy.md`, `docs/superpowers/plans/README.md`

**Interfaces:**
- Produces: `read_texts(path: Path) -> list[str]` (plain lines or JSONL objects with `"text"`, blank lines skipped, each cut to 10,000 chars); `replay(texts, post, rate_per_min, sleep=time.sleep) -> dict[str, int]` (`sent`, `ok`, `failed`; honours `Retry-After` on 429); CLI `python scripts/replay_texts.py --file F --base-url URL [--rate 50] [--limit N]` with the key in `MODERATION_API_KEY`.

- [ ] **Step 1: Write the failing test**

`apps/api/tests/test_replay_texts.py`:

```python
import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "replay_texts", Path(__file__).parents[1] / "scripts" / "replay_texts.py"
)
rt = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rt)


class Resp:
    def __init__(self, status_code, headers=None):
        self.status_code = status_code
        self.headers = headers or {}


def test_read_texts(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text(
        'first line\n\n{"text": "from json"}\n{"text": ""}\n' + "x" * 10005 + "\n",
        encoding="utf-8",
    )
    texts = rt.read_texts(p)
    assert texts[:2] == ["first line", "from json"]
    assert len(texts) == 3 and len(texts[2]) == 10000


def test_replay_paces_and_backs_off():
    sleeps, codes = [], iter([200, 429, 200])

    def post(_text):
        code = next(codes)
        return Resp(code, {"Retry-After": "7"} if code == 429 else {})

    counts = rt.replay(["a", "b", "c"], post, rate_per_min=60, sleep=sleeps.append)
    assert counts == {"sent": 3, "ok": 2, "failed": 1}
    assert sleeps == [1.0, 7.0, 1.0, 1.0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_replay_texts.py -q`
Expected: FAIL — `FileNotFoundError` for `scripts/replay_texts.py`.

- [ ] **Step 3: Implement**

`apps/api/scripts/replay_texts.py`:

```python
"""Send texts to POST /v1/moderate/text at a steady rate.

Used by the owner to fill the review queue and the shadow window (Phase 3 exit cycle) with
collected public comments. Lines are plain text or JSONL objects with a "text" field; each is
sent once. The API key comes from MODERATION_API_KEY. Needs httpx (installed with ".[dev]").

    MODERATION_API_KEY=mk_live_... python scripts/replay_texts.py \
        --file ../../data/raw/replay.txt --base-url https://<space>.hf.space --rate 50 --limit 1200
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

MAX_CHARS = 10000


def read_texts(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        text = json.loads(line).get("text", "") if line.startswith("{") else line
        if text.strip():
            out.append(text[:MAX_CHARS])
    return out


def replay(
    texts: list[str],
    post: Callable[[str], object],
    rate_per_min: float,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    counts = {"sent": 0, "ok": 0, "failed": 0}
    interval = 60.0 / rate_per_min
    for text in texts:
        r = post(text)
        counts["sent"] += 1
        counts["ok" if r.status_code == 200 else "failed"] += 1
        if r.status_code == 429:
            sleep(float(r.headers.get("Retry-After", "1")))
        sleep(interval)
    return counts


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--rate", type=float, default=50.0, help="requests per minute (key default: 60)")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    key = os.environ.get("MODERATION_API_KEY")
    if not key:
        sys.exit("set MODERATION_API_KEY")
    import httpx

    texts = read_texts(a.file)[: a.limit]
    with httpx.Client(
        base_url=a.base_url.rstrip("/"), headers={"Authorization": f"Bearer {key}"}, timeout=30
    ) as client:
        counts = replay(
            texts, lambda t: client.post("/v1/moderate/text", json={"text": t}), a.rate
        )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd apps/api && .venv/Scripts/python -m pytest tests/test_replay_texts.py -q`
Expected: PASS. Then `make test` and `make lint` — PASS.

- [ ] **Step 5: Governance runbook in `docs/deploy.md`**

Change the `ENFORCE_ACTIVE_VERSION` row of the Space variables table to `` `true` after the bootstrap in section 6 (Phase 3) `` and add rows `` | `SHADOW_TEXT_DETECTOR` | variable | `none`; `onnx` while a text candidate is in shadow | `` and `` | `SHADOW_TEXT_MODEL_PATH` | variable | `./artifacts/text-shadow` (default) | ``. Append a new section:

```markdown
## 6. Review and model governance (Phase 3)

All commands run from the repository root with `DATABASE_URL` set to the Supabase pooler URI (section 2). API commands use `apps/api/.venv/Scripts/python -m moderation_api.cli` (run inside `apps/api`); ml commands use `ml/.venv/Scripts/python -m …`.

**Tables.** The Phase 3 migration runs at container start and enables RLS on `shadow_predictions` and `audit_log` and revokes `anon`/`authenticated` itself. Check Supabase → Advisors: both show "RLS enabled, no policy". If not, run the SQL block in section 2.

**Roles.** A user signs in to the console once, then: `python -m moderation_api.cli set-role --id <supabase user id> --role reviewer` (or `admin`). The user id is shown on `/review` to users without the role. Every change is in `audit_log` (`user.role_changed`).

**Artifact layout in `HF_MODEL_REPO`.** `text/` = the active text model (what the Space loads), `text-shadow/` = the text model in shadow, `versions/<version>/` = every registered version, kept for rollback. Upload a directory with `hf upload <owner>/moderation-artifacts <local dir> <path in repo> --repo-type model`; download one with `hf download <owner>/moderation-artifacts --include "versions/<version>/*" --local-dir <dir> --repo-type model`.

**Bootstrap (once).** For the model currently in `text/` (and `image/` when `IMAGE_DETECTOR=clip`):
1. Upload the same directory to `versions/<version>/` (`version` = its `version.txt`).
2. `ml/.venv/Scripts/python -m moderation_ml.export.register --artifact <local dir> --uri hf://<owner>/moderation-artifacts/versions/<version> --detector text --actor <you>`
3. `python -m moderation_api.cli promote <version> active --actor <you>` (allowed because the detector has no active version yet).
4. Set the Space variable `ENFORCE_ACTIVE_VERSION=true` and restart. `/health` must answer 200; if the container stops, its log says which version does not match.

**Candidate → shadow.**
1. Upload the new artifact to `versions/<version>/` and to `text-shadow/`.
2. Register it (as in bootstrap step 2).
3. `/admin/models` → "Start shadow" (or `promote <version> shadow`).
4. Set `SHADOW_TEXT_DETECTOR=onnx` and restart. Live text requests are now also scored by the shadow; the report is at `/admin/models/<version>`.

**Shadow → active.**
1. When the report shows ≥ 1,000 predictions, "Activate" (or `promote <version> active [--note "…"]`). A 409 lists what blocks it; an override note lifts only the agreement rule.
2. Upload the candidate directory to `text/` (same file names as before, so every file is replaced).
3. Set `SHADOW_TEXT_DETECTOR=none` and restart. With `ENFORCE_ACTIVE_VERSION=true` the container refuses to start if `text/version.txt` is not the active row, so upload before restarting.

**Rollback.** `/admin/models` → "Roll back to this" on the previous version (or `promote <old version> active`), download `versions/<old version>/`, upload it to `text/`, restart.

**Retention purge.** Add the repository secret `DATABASE_URL` (pooler URI) in GitHub → Settings → Secrets and variables → Actions. `.github/workflows/purge-inputs.yml` runs daily at 03:17 UTC; run it once by hand (Actions → purge-inputs → Run workflow) and check the log line `purged inputs of N requests`.
```

- [ ] **Step 6: Report skeleton and plan index**

`docs/phase-reports/phase3.md`:

```markdown
# Phase 3 report: human review and governance

Working record of Phase 3 results. Every value below is copied from the database, the console or a command's output, or marked **pending**. No numbers are estimated.

Plan: `docs/superpowers/plans/2026-12-10-phase3-review-governance.md`. Spec: `docs/spec/09-review-governance.md`.

Status: **in progress**. Code is in place; the full cycle (exit criterion 1) needs the owner steps in Task 16.

## Review

| measure | value | source |
| --- | --- | --- |
| reviewers (role reviewer/admin) | pending | `users` |
| items reviewed (agreed / overturned / skipped) | pending | `/v1/review/stats` |
| double-reviewed items (κ n) | pending | `/v1/review/stats` |
| Cohen's κ | pending | `/v1/review/stats` |

## Retraining cycle

| step | value | source |
| --- | --- | --- |
| export file and new items (overturned) | pending | `export_review.py` output |
| candidate version | pending | `version.txt` |
| candidate metrics vs active (overall and per-language macro-F1) | pending | `metrics.json` |
| robustness / bias suites passed | pending | `metrics.json` |
| shadow window (dates) | pending | `shadow_predictions` |
| shadow predictions | pending | shadow report |
| agreement with live label | pending | shadow report |
| accuracy on reviewed items (shadow / live, n) | pending | shadow report |
| promotion (date, override note if any) | pending | `audit_log` |
| rollback test (date, result) | pending | `audit_log`, `/health` |

## Governance checks

- `ENFORCE_ACTIVE_VERSION=true` on the Space: pending.
- Purge workflow first run (requests purged): pending.
- Audit log covers model changes, review decisions, key revocations, role changes, deletions, purges: pending (query `SELECT action, count(*) FROM audit_log GROUP BY action`).

## Known gaps

- Only the text detector can run in shadow.
- How many live requests per day the API receives is unknown, so the shadow window length is unknown.
```

In `docs/superpowers/plans/README.md` change the Phase 3 row to `| 3 Review and governance | \`2026-12-10-phase3-review-governance.md\` | ready (planned early by owner request; run after Phase 2) |`.

- [ ] **Step 7: Commit**

```bash
git add apps/api/scripts/replay_texts.py apps/api/tests/test_replay_texts.py docs/deploy.md docs/phase-reports/phase3.md docs/superpowers/plans/README.md
git commit -m "docs: Phase 3 governance runbook, replay tool and report skeleton"
```

### Task 16: One full cycle (owner)

No new code. Each step records its evidence in `docs/phase-reports/phase3.md`. Commands as in `docs/deploy.md` section 6.

- [ ] **Step 1 (owner): deploy.** Merge the Phase 3 branch into `main`; wait for `deploy-api` to finish; `curl https://<space>.hf.space/health` → 200. Supabase Advisors: `shadow_predictions` and `audit_log` show "RLS enabled, no policy".
- [ ] **Step 2 (owner): bootstrap and enforce.** Register and promote the current text artifact (and image, if enabled) to `active`; set `ENFORCE_ACTIVE_VERSION=true`; restart; `/health` → 200.
- [ ] **Step 3 (owner): purge job.** Add the `DATABASE_URL` repository secret; run `purge-inputs` by hand; record the output line.
- [ ] **Step 4 (owner + reviewers): review ≥ 300 items.** Grant roles with `set-role`. Fill the queue with `scripts/replay_texts.py` (a key with `store_inputs` on; collected public comments only; optionally raise `REVIEW_SAMPLE_RATE` on the Space for the replay window and set it back afterwards). Review in `/review` until `reviewed_since_last_model ≥ 300`; a second reviewer works the second-review items so κ has data. Export within 30 days of reviewing (the purge removes inputs after that).
- [ ] **Step 5 (owner): export.** `DATABASE_URL=… ml/.venv/Scripts/python -m moderation_ml.data.export_review` → `data/processed/review_<date>.jsonl` (not committed) and `ml/data/manifests/review_<date>.sha256`. Commit the manifest:
  ```bash
  git add ml/data/manifests/review_*.sha256
  git commit -m "chore(ml): manifest of exported review items"
  ```
- [ ] **Step 6 (owner): retrain.** Upload the review JSONL with the other processed data to the Kaggle dataset used by `ml/notebooks/train_kaggle.ipynb` and run it (Phase 2 notebook; it trains on every `data/processed/*.jsonl`, so the review file joins automatically with overturned items weighted 2.0). Evaluate with the suites (`python -m moderation_ml.eval.evaluate …` as in Phase 2) so `metrics.json` has `robustness` and `bias`.
- [ ] **Step 7 (owner): register and shadow.** Upload to `versions/<version>/` and `text-shadow/`; register; "Start shadow"; set `SHADOW_TEXT_DETECTOR=onnx`; restart. Keep replaying traffic until the shadow report shows ≥ 1,000 predictions. Record the report.
- [ ] **Step 8 (owner): promote.** "Activate" in `/admin/models` (an override note only if agreement < 85% and the disagreements were checked); upload the candidate to `text/`; set `SHADOW_TEXT_DETECTOR=none`; restart; moderate one text in the playground and check `model_version` is the new version.
- [ ] **Step 9 (owner): rollback test.** "Roll back to this" on the previous version; put `versions/<previous>/` into `text/`; restart; check `model_version` in a playground response is the previous version. Then roll forward again the same way (or keep the previous model if the new one disappointed) and record the decision.
- [ ] **Step 10 (owner + agent): report and gates.** Fill `docs/phase-reports/phase3.md` (κ, counts, versions, shadow report, audit counts). Tick the Phase 3 boxes in `docs/spec/14-roadmap-gates.md` that are met (leave others open with a one-line reason); set the Phase 3 row in `docs/superpowers/plans/README.md` to `done` or `in progress`.
  ```bash
  git add docs/phase-reports/phase3.md docs/spec/14-roadmap-gates.md docs/superpowers/plans/README.md docs/superpowers/plans/2026-12-10-phase3-review-governance.md
  git commit -m "docs: Phase 3 cycle results and exit status"
  ```

---

## Phase 3 exit checklist

- [ ] Review endpoints and `/review` page; second-reviewer agreement with κ displayed (Tasks 3, 4, 13)
- [ ] Feedback creates review items and shows the developer's correction (Task 4; feedback routing exists since Phase 1)
- [ ] Model registry CLI (`register.py`, `cli models/promote/shadow-report`), shadow runner, promotion rules, rollback (Tasks 6–8, 10)
- [ ] `ENFORCE_ACTIVE_VERSION` refuses mismatched artifacts (Task 9) and is on in production (Task 16.2)
- [ ] Audit log written for every state change (Tasks 2, 4–7, 10)
- [ ] `DELETE /v1/requests/{id}` and the daily retention purge (Task 5; first production run Task 16.3)
- [ ] One full cycle: ≥ 300 reviewed → export → retrain → register → shadow ≥ 1,000 → report → promote → rollback tested (Task 16)

## Self-review notes

- Spec 09 coverage: review queue Agree/Overturn/Skip (T4, T13), every-10th second review + κ on the dashboard (T3, T4, T13), feedback → review item with the correction shown (T4), `export_review.py` with weight 2.0 for overturned (T11, T12), 300 counter (T4, T13), states and promotion rules incl. override note, 2-point metric rule, suites, retire on promote, rollback (T6, T7, T14), shadow scoring into `shadow_predictions` (T8), shadow report fields (T6, T14), `ENFORCE_ACTIVE_VERSION` (T9), audit log incl. key revocations (T1, T2, T4–T7, T10). The policy-engine section of spec 09 is unchanged in Phase 3 (Phase 2 edits it).
- Spec 13 coverage: purge job command and schedule (T5), review items keep text until reviewed (T5), deletion endpoint (T5), roles enforced server-side on `/v1/review` and `/v1/models` (T2, T4, T7). The redaction of explanations for `store_inputs=false` closes a gap found while planning (Decision 9).
- Spec 03 coverage: `shadow_predictions` arrives in Phase 3 as the spec says; `audit_log` documented; partial unique index on active versions (T1).
- Spec 10 coverage: `/review` and `/admin/models` (T13, T14); `/admin/models/<version>` report (T14).
- Types used across tasks: `DECIDED` (T4) in T5 and T6; `selected_for_second_review` (T3) patched in T4 tests at `moderation_api.services.review.selected_for_second_review`; `write_audit` keyword-only signature (T2) used in T4–T7; `PromotionBlocked.reasons` (T6) → `ApiError(extra={"reasons"})` (T7) → `Problem.reasons` (T13) → `needsOverrideOnly` (T14); reason strings "N shadow predictions; need at least 1000" and "agreement with active … give an override note to proceed" are asserted in T6, T7, T14; `registry.versions()/shadow_versions()` (T8) used by `version_problems` (T9); stub shadow version `text-stub-shadow-0.0.2` in T8 and T9; e2e seed versions `text-stub-0.0.1`/`text-stub-0.0.2` (T13) used in T14; `record_weight` (T11) used in T12; review JSONL fields follow `moderation_ml.schema.Record`.
- Shared-file edits with Phase 2: `routers/moderate.py` (T8, two added lines), `finetune_xlmr.py` (T12, additive), specs 02/09 (notes appended). Every other file Phase 3 modifies is untouched by the Phase 2 plan.

