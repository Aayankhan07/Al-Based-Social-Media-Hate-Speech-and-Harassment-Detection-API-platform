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
