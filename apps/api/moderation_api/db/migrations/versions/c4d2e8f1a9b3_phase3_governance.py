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
