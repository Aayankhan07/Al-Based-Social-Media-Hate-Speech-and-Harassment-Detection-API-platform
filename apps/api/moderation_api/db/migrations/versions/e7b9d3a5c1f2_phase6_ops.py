"""phase 6: usage_daily, rate_limit_buckets, metrics_history

Revision ID: e7b9d3a5c1f2
Revises: c4d2e8f1a9b3
Create Date: 2026-12-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e7b9d3a5c1f2"
# The head when Phase 6 started (Phase 3's governance migration); see the plan's preconditions.
down_revision: str | Sequence[str] | None = "c4d2e8f1a9b3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = ("usage_daily", "rate_limit_buckets", "metrics_history")


def _created_at() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    op.create_table(
        "usage_daily",
        sa.Column("api_key_id", sa.String(), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("endpoint", sa.String(), nullable=False),
        sa.Column("label", sa.String(), nullable=False),
        sa.Column("count", sa.Integer(), nullable=False),
        _created_at(),
        sa.PrimaryKeyConstraint("api_key_id", "date", "endpoint", "label"),
    )
    op.create_table(
        "rate_limit_buckets",
        sa.Column("key_id", sa.String(), nullable=False),
        sa.Column("tokens", sa.Float(), nullable=False),
        sa.Column("updated_s", sa.Float(), nullable=False),
        sa.Column("allowed", sa.Boolean(), server_default=sa.true(), nullable=False),
        _created_at(),
        sa.PrimaryKeyConstraint("key_id"),
    )
    op.create_table(
        "metrics_history",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("detector", sa.String(), nullable=False),
        sa.Column("model_version", sa.String(), nullable=False),
        sa.Column("metric", sa.String(), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("n", sa.Integer(), nullable=False),
        sa.Column("sample_date", sa.Date(), nullable=False),
        sa.Column("detail", sa.JSON(), nullable=False),
        _created_at(),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "detector", "metric", "model_version", "sample_date", name="uq_metrics_history_sample"
        ),
    )
    if op.get_context().dialect.name == "postgresql":
        _lock_down_postgres()


def _lock_down_postgres() -> None:
    # Same pattern as Phase 3: RLS without policies plus revoking the Supabase API roles; the
    # API connects as the table owner. Plain Postgres has no anon role, hence the guard.
    for table in TABLES:
        op.execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY")
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') "
        "AND EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN "
        "REVOKE ALL ON public.usage_daily, public.rate_limit_buckets, public.metrics_history "
        "FROM anon, authenticated; "
        "END IF; END $$;"
    )


def downgrade() -> None:
    for table in reversed(TABLES):
        op.drop_table(table)
