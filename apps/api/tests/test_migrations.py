import io
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text

from moderation_api.db.base import Base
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


PHASE6 = "e7b9d3a5c1f2"
PHASE6_TABLES = {"usage_daily", "rate_limit_buckets", "metrics_history"}


def _previous(cfg) -> str:
    return ScriptDirectory.from_config(cfg).get_revision(PHASE6).down_revision


def test_phase6_upgrade_and_downgrade(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'p6.sqlite').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    cfg = Config(str(API_DIR / "alembic.ini"))
    try:
        command.upgrade(cfg, "head")
        insp = inspect(create_engine(url))
        assert PHASE6_TABLES <= set(insp.get_table_names())
        pk = insp.get_pk_constraint("usage_daily")["constrained_columns"]
        assert pk == ["api_key_id", "date", "endpoint", "label"]
        uniques = {u["name"] for u in insp.get_unique_constraints("metrics_history")}
        assert "uq_metrics_history_sample" in uniques
        command.downgrade(cfg, _previous(cfg))
        assert not PHASE6_TABLES & set(inspect(create_engine(url)).get_table_names())
    finally:
        get_settings.cache_clear()


def test_phase6_postgres_sql_locks_down_new_tables(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/x")
    get_settings.cache_clear()
    buf = io.StringIO()
    cfg = Config(str(API_DIR / "alembic.ini"), output_buffer=buf)
    try:
        command.upgrade(cfg, f"{_previous(cfg)}:{PHASE6}", sql=True)
    finally:
        get_settings.cache_clear()
    sql = buf.getvalue()
    for t in sorted(PHASE6_TABLES):
        assert f"ALTER TABLE public.{t} ENABLE ROW LEVEL SECURITY" in sql
    assert (
        "REVOKE ALL ON public.usage_daily, public.rate_limit_buckets, public.metrics_history "
        "FROM anon, authenticated" in sql
    )


def test_phase6_upgrade_keeps_existing_rows(tmp_path, monkeypatch):
    # The migration runs at service start on a database that already holds data.
    url = f"sqlite:///{(tmp_path / 'p6data.sqlite').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    cfg = Config(str(API_DIR / "alembic.ini"))
    try:
        command.upgrade(cfg, _previous(cfg))
        engine = create_engine(url)
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO users (id, email, role) "
                    "VALUES ('u_1', 'a@example.com', 'developer')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO api_keys (id, user_id, name, environment, prefix, key_hash, "
                    "rate_limit_per_min, store_inputs) "
                    "VALUES ('key_1', 'u_1', 'dev', 'test', 'mk_test_abc', :h, 60, 1)"
                ),
                {"h": "x" * 64},
            )
            conn.execute(
                text(
                    "INSERT INTO requests (id, api_key_id, endpoint, model_version, "
                    "language_requested, language_detected, label, scores, confidence, "
                    "target_groups, policy_category, severity, recommended_action, needs_review, "
                    "explanation, input_hash, latency_ms) VALUES ('req_1', 'key_1', 'text', 'v', "
                    "'auto', 'en', 'neutral', '{}', 1.0, '[]', 'none', 'none', 'allow', 0, "
                    "'{}', 'h', 1)"
                )
            )
        engine.dispose()
        command.upgrade(cfg, "head")
        engine = create_engine(url)
        with engine.connect() as conn:
            assert conn.execute(text("SELECT email FROM users")).scalars().all() == [
                "a@example.com"
            ]
            assert conn.execute(text("SELECT id FROM api_keys")).scalars().all() == ["key_1"]
            assert conn.execute(text("SELECT id FROM requests")).scalars().all() == ["req_1"]
            for t in sorted(PHASE6_TABLES):
                assert conn.execute(text(f"SELECT count(*) FROM {t}")).scalar() == 0
        engine.dispose()
    finally:
        get_settings.cache_clear()


def test_phase6_orm_matches_migrated_schema(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'p6orm.sqlite').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    try:
        command.upgrade(Config(str(API_DIR / "alembic.ini")), "head")
        insp = inspect(create_engine(url))
        for name in sorted(PHASE6_TABLES):
            migrated = {c["name"]: c["nullable"] for c in insp.get_columns(name)}
            orm = {c.name: c.nullable for c in Base.metadata.tables[name].columns}
            assert migrated.keys() == orm.keys(), name

            # Phase 3 tables do the same, so only compare the columns the model declares NOT NULL.
            for col, nullable in orm.items():
                if not nullable:
                    assert migrated[col] is False, (name, col)
    finally:
        get_settings.cache_clear()


def test_key_rules_upgrade_keeps_existing_keys_and_downgrades(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'rules.sqlite').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    cfg = Config(str(API_DIR / "alembic.ini"))
    try:
        command.upgrade(cfg, PHASE6)
        with create_engine(url).begin() as c:
            c.execute(text("INSERT INTO users (id, email, role) VALUES ('u', 'e', 'developer')"))
            c.execute(
                text(
                    "INSERT INTO api_keys (id, user_id, name, environment, prefix, key_hash, "
                    "rate_limit_per_min, store_inputs) "
                    "VALUES ('k', 'u', 'n', 'test', 'p', 'h', 60, 1)"
                )
            )
        command.upgrade(cfg, "head")
        with create_engine(url).connect() as c:
            row = c.execute(text("SELECT strictness, block_words, allow_words FROM api_keys")).one()
        assert tuple(row) == ("medium", "[]", "[]")
        command.downgrade(cfg, PHASE6)
        insp = inspect(create_engine(url))
        assert "image_matches" not in insp.get_table_names()
        assert "strictness" not in {c["name"] for c in insp.get_columns("api_keys")}
    finally:
        get_settings.cache_clear()


def test_image_matches_is_locked_down_on_postgres(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/x")
    get_settings.cache_clear()
    buf = io.StringIO()
    try:
        command.upgrade(
            Config(str(API_DIR / "alembic.ini"), output_buffer=buf), f"{PHASE6}:head", sql=True
        )
    finally:
        get_settings.cache_clear()
    sql = buf.getvalue()
    assert "ALTER TABLE public.image_matches ENABLE ROW LEVEL SECURITY" in sql
    assert "REVOKE ALL ON public.image_matches FROM anon, authenticated" in sql
