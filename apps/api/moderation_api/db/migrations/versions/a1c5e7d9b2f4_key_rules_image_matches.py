"""per-key rules (strictness, word lists) and reviewed-image matches

Revision ID: a1c5e7d9b2f4
Revises: e7b9d3a5c1f2
Create Date: 2026-12-16
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a1c5e7d9b2f4"
down_revision: str | Sequence[str] | None = "e7b9d3a5c1f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "api_keys",
        sa.Column("strictness", sa.String(), server_default="medium", nullable=False),
    )
    for name in ("block_words", "allow_words"):
        op.add_column(
            "api_keys", sa.Column(name, sa.JSON(), server_default=sa.text("'[]'"), nullable=False)
        )
    op.add_column("requests", sa.Column("image_phash", sa.String(), nullable=True))
    op.create_table(
        "image_matches",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("sha256", sa.String(), nullable=False),
        sa.Column("phash", sa.String(), nullable=True),
        sa.Column("label", sa.String(), nullable=False),
        sa.Column("target_groups", sa.JSON(), nullable=False),
        sa.Column("request_id", sa.String(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_image_matches_sha256", "image_matches", ["sha256"], unique=True)
    op.create_index("ix_image_matches_request_id", "image_matches", ["request_id"])
    if op.get_context().dialect.name == "postgresql":
        # Same pattern as Phases 3 and 6: RLS without policies, no access for the Supabase roles.
        op.execute("ALTER TABLE public.image_matches ENABLE ROW LEVEL SECURITY")
        op.execute(
            "DO $$ BEGIN "
            "IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') "
            "AND EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN "
            "REVOKE ALL ON public.image_matches FROM anon, authenticated; "
            "END IF; END $$;"
        )


def downgrade() -> None:
    op.drop_table("image_matches")
    op.drop_column("requests", "image_phash")
    for name in ("allow_words", "block_words", "strictness"):
        op.drop_column("api_keys", name)
