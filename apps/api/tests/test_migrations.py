import io
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from moderation_api.settings import get_settings

API_DIR = Path(__file__).resolve().parents[1]


def test_upgrade_head_with_percent_encoded_url(tmp_path, monkeypatch):
    # URL-encoded passwords contain "%" (e.g. "%40" for "@"); alembic's config
    # parser treats "%" as interpolation and used to crash at container start.
    db = tmp_path / "a%40b.sqlite"
    url = f"sqlite:///{db.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    try:
        command.upgrade(Config(str(API_DIR / "alembic.ini")), "head")
    finally:
        get_settings.cache_clear()
    assert "api_keys" in inspect(create_engine(url)).get_table_names()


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
        assert "uq_model_versions_one_active" in {
            i["name"] for i in insp.get_indexes("model_versions")
        }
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
            Config(str(API_DIR / "alembic.ini"), output_buffer=buf),
            f"ee393adf1729:{PHASE3}",
            sql=True,
        )
    finally:
        get_settings.cache_clear()
    sql = buf.getvalue()
    assert "ALTER TABLE public.audit_log ENABLE ROW LEVEL SECURITY" in sql
    assert (
        "REVOKE ALL ON public.shadow_predictions, public.audit_log FROM anon, authenticated" in sql
    )
    assert "WHERE status = 'active'" in sql
