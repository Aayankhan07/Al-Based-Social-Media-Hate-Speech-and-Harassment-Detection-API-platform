import pytest
from sqlalchemy.pool import StaticPool

from moderation_api.db.session import make_engine


def test_memory_sqlite_shares_one_connection():
    assert isinstance(make_engine("sqlite+pysqlite:///:memory:").pool, StaticPool)


def test_file_sqlite_gets_a_real_pool(tmp_path):
    # One shared connection across request threads corrupts reads under load.
    eng = make_engine(f"sqlite:///{tmp_path / 'x.db'}")
    assert not isinstance(eng.pool, StaticPool)


def test_postgres_pool_sized_from_settings_without_pre_ping():
    # Each pre-ping is an extra round trip to a possibly distant database.
    eng = make_engine("postgresql+psycopg://u:p@db.invalid/x", pool_size=20, max_overflow=30)
    assert eng.pool.size() == 20
    assert eng.pool._max_overflow == 30
    assert eng.pool._pre_ping is False
    assert eng.pool._recycle == 300


def test_postgres_connect_timeout_is_bounded(monkeypatch):
    eng = make_engine("postgresql+psycopg://u:p@db.invalid/x")
    seen = {}

    def fake_connect(*args, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("no connection in this test")

    monkeypatch.setattr(eng.dialect, "connect", fake_connect)
    with pytest.raises(RuntimeError):
        eng.pool._creator()
    assert seen["connect_timeout"] == 10


@pytest.mark.parametrize("memory", [True, False])
def test_failed_statement_does_not_carry_bound_parameters(tmp_path, memory):
    # SQLAlchemy errors quote their parameters (raw user text) and uvicorn logs tracebacks.
    from sqlalchemy import text
    from sqlalchemy.exc import IntegrityError

    url = "sqlite+pysqlite:///:memory:" if memory else f"sqlite:///{tmp_path / 'p.db'}"
    eng = make_engine(url)
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE t (id TEXT PRIMARY KEY)"))
        conn.execute(text("INSERT INTO t VALUES ('RAW-USER-TEXT')"))
    with pytest.raises(IntegrityError) as err, eng.begin() as conn:
        conn.execute(text("INSERT INTO t VALUES (:v)"), {"v": "RAW-USER-TEXT"})
    assert "RAW-USER-TEXT" not in str(err.value)


def test_every_engine_branch_hides_parameters():
    for url in ("sqlite+pysqlite:///:memory:", "sqlite:///x.db", "postgresql+psycopg://u:p@h/x"):
        assert make_engine(url).hide_parameters is True
