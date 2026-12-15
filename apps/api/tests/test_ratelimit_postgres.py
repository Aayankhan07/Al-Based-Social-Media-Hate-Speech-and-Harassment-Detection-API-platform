import threading
import time

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import QueuePool

from moderation_api.db.base import Base
from moderation_api.db.models import ApiKey, RateLimitBucket
from moderation_api.db.session import make_engine, make_session_factory
from moderation_api.errors import ApiError
from moderation_api.ratelimit import (
    PostgresTokenBucketLimiter,
    TokenBucketLimiter,
    _bucket_statement,
    build_limiter,
)
from moderation_api.settings import Settings
from tests.conftest import TEST_DB


def _factory(url: str):
    engine = make_engine(url)
    Base.metadata.create_all(engine)
    return make_session_factory(engine)


def _file_url(tmp_path) -> str:
    return f"sqlite+pysqlite:///{(tmp_path / 'rl.sqlite').as_posix()}"


def _row(sf, key_id):
    with sf() as db:
        return db.get(RateLimitBucket, key_id)


def test_bucket_allows_then_blocks_and_refills(tmp_path):
    t = [1000.0]
    lim = PostgresTokenBucketLimiter(_factory(_file_url(tmp_path)), clock=lambda: t[0])
    for i in range(3):
        ok, remaining, _ = lim.check("k", per_min=3)
        assert ok and remaining == 2 - i
    ok, remaining, retry = lim.check("k", per_min=3)
    assert not ok and remaining == 0 and retry >= 1
    t[0] += 20.0  # one token every 20 s at 3/min
    assert lim.check("k", per_min=3)[0]


def test_denied_keeps_refilled_fraction_and_retry_after(tmp_path):
    t = [1000.0]
    sf = _factory(_file_url(tmp_path))
    lim = PostgresTokenBucketLimiter(sf, clock=lambda: t[0])
    for _ in range(3):
        lim.check("k", per_min=3)
    t[0] += 10.0  # half a token back
    ok, remaining, retry = lim.check("k", per_min=3)
    assert not ok and remaining == 0 and retry == 10  # ceil(0.5 / (3/60))
    row = _row(sf, "k")
    assert row.tokens == pytest.approx(0.5) and row.allowed is False


def test_updated_s_never_moves_backwards(tmp_path):
    t = [1000.0]
    sf = _factory(_file_url(tmp_path))
    lim = PostgresTokenBucketLimiter(sf, clock=lambda: t[0])
    lim.check("k", per_min=60)
    t[0] = 900.0  # a replica whose clock is 100 s behind
    ok, remaining, _ = lim.check("k", per_min=60)
    assert ok and remaining == 58  # no negative elapsed, no refill
    assert _row(sf, "k").updated_s == 1000.0


def test_two_replicas_share_one_bucket(tmp_path):
    # Two engines on one database file stand in for two API processes.
    t = [1000.0]
    a = PostgresTokenBucketLimiter(_factory(_file_url(tmp_path)), clock=lambda: t[0])
    b = PostgresTokenBucketLimiter(_factory(_file_url(tmp_path)), clock=lambda: t[0])
    allowed = [(a if i % 2 == 0 else b).check("k", per_min=4)[0] for i in range(8)]
    assert sum(allowed) == 4


def test_lowered_limit_caps_tokens(tmp_path):
    t = [1000.0]
    sf = _factory(_file_url(tmp_path))
    lim = PostgresTokenBucketLimiter(sf, clock=lambda: t[0])
    lim.check("k", per_min=60)
    t[0] += 600
    ok, remaining, _ = lim.check("k", per_min=2)
    assert ok and remaining == 1
    assert _row(sf, "k").tokens == 1.0


def test_check_is_one_statement(tmp_path):
    sf = _factory(_file_url(tmp_path))
    lim = PostgresTokenBucketLimiter(sf)
    seen: list[str] = []
    event.listen(sf.kw["bind"], "before_cursor_execute", lambda c, cur, stmt, *a: seen.append(stmt))
    lim.check("k", per_min=5)  # first call: inserts
    lim.check("k", per_min=5)  # second call: updates
    assert len(seen) == 2  # exactly one statement per check


def test_statement_compiles_for_postgres():
    sql = str(_bucket_statement("k", 60, 1.0).compile(dialect=postgresql.dialect()))
    assert "ON CONFLICT (key_id) DO UPDATE" in sql
    assert "RETURNING rate_limit_buckets.tokens, rate_limit_buckets.allowed" in sql
    assert "FOR UPDATE" not in sql
    # The refill reads the stored row; the new clock reading is the proposed row's value.
    assert "rate_limit_buckets.updated_s" in sql and "excluded.updated_s" in sql


def test_build_limiter(settings, tmp_path):
    sf = _factory(_file_url(tmp_path))
    assert isinstance(build_limiter(settings, sf), TokenBucketLimiter)
    settings.rate_limit_backend = "postgres"
    lim = build_limiter(settings, sf)
    assert isinstance(lim, PostgresTokenBucketLimiter)
    settings.rate_limit_backend = "redis"
    with pytest.raises(ValueError, match="RATE_LIMIT_BACKEND"):
        build_limiter(settings, sf)


def test_memory_backend_unchanged_and_never_touches_the_database(settings, tmp_path):
    sf = _factory(_file_url(tmp_path))
    lim = build_limiter(settings, sf)
    seen: list[str] = []
    event.listen(sf.kw["bind"], "before_cursor_execute", lambda *a: seen.append(a[2]))
    t = [0.0]
    lim._clock = lambda: t[0]
    assert [lim.check("k", 3)[0] for _ in range(4)] == [True, True, True, False]
    assert seen == []


def test_in_memory_sqlite_check_works_beside_an_open_request_session(app, db):
    # StaticPool shares one connection: the check runs on another thread while the request
    # session (which has read the key row) is still open, and must neither fail nor break it.
    lim = PostgresTokenBucketLimiter(app.state.session_factory)
    assert db.query(RateLimitBucket).count() == 0
    assert lim.check("k", per_min=5)[0]
    assert db.query(RateLimitBucket).count() == 1
    db.add(RateLimitBucket(key_id="after", tokens=1.0, updated_s=1.0))
    db.commit()
    assert db.get(RateLimitBucket, "after") is not None


class _Gate:
    """A clock that blocks its first reading until released."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self._first = True

    def __call__(self) -> float:
        if self._first:
            self._first = False
            self.entered.set()
            self.release.wait(10)
        return 1000.0


def test_hanging_check_times_out_within_bound(tmp_path):
    gate = _Gate()
    lim = PostgresTokenBucketLimiter(
        _factory(_file_url(tmp_path)), clock=gate, timeout_s=0.2, max_workers=1
    )
    start = time.monotonic()
    with pytest.raises(ApiError) as exc:
        lim.check("k", per_min=5)
    assert time.monotonic() - start < 2
    assert exc.value.status == 503 and exc.value.type == "rate_limiter_unavailable"
    assert exc.value.headers == {"Retry-After": "1"}
    gate.release.set()
    lim._pool.shutdown(wait=True)


def test_cancelled_queued_check_spends_no_token(tmp_path):
    gate = _Gate()
    sf = _factory(_file_url(tmp_path))
    lim = PostgresTokenBucketLimiter(sf, clock=gate, timeout_s=0.2, max_workers=1)
    errors: list[ApiError] = []

    def first() -> None:
        try:
            lim.check("blocked", per_min=5)
        except ApiError as e:
            errors.append(e)

    th = threading.Thread(target=first)
    th.start()
    assert gate.entered.wait(5)  # the single worker is now busy
    with pytest.raises(ApiError):
        lim.check("queued", per_min=5)  # waits in the queue, times out, is cancelled
    th.join()
    gate.release.set()
    lim._pool.shutdown(wait=True)
    assert _row(sf, "queued") is None


def test_database_error_is_503_with_retry_after(tmp_path, monkeypatch):
    lim = PostgresTokenBucketLimiter(_factory(_file_url(tmp_path)))

    def boom(*a, **k):
        raise OperationalError("SELECT secret", {}, Exception("connection refused"))

    monkeypatch.setattr(lim, "_run", boom)
    with pytest.raises(ApiError) as exc:
        lim.check("k", per_min=5)
    assert exc.value.status == 503 and exc.value.type == "rate_limiter_unavailable"
    assert exc.value.headers == {"Retry-After": "1"}
    assert exc.value.detail == "The rate limiter is unavailable; retry shortly"


@pytest.mark.skipif(not TEST_DB.startswith("postgresql"), reason="needs Postgres (CI)")
def test_autocommit_on_postgres_and_pool_isolation_restored():
    engine = make_engine(TEST_DB, pool_size=1, max_overflow=0)  # one connection, reused
    Base.metadata.create_all(engine)
    sf = make_session_factory(engine)
    seen: list[tuple[bool, object]] = []

    def record(conn, cur, stmt, *a):
        raw = conn.connection.dbapi_connection  # the psycopg connection
        seen.append((raw.autocommit, raw.info.transaction_status))

    event.listen(engine, "before_cursor_execute", record)
    lim = PostgresTokenBucketLimiter(sf)
    assert lim.check("k_autocommit", per_min=5)[0]
    from psycopg.pq import TransactionStatus

    assert seen == [(True, TransactionStatus.IDLE)]  # autocommit, no BEGIN sent
    with engine.connect() as c:  # the very same pooled connection (pool_size=1)
        assert c.connection.dbapi_connection.autocommit is False
        assert c.execute(text("SHOW transaction_isolation")).scalar() == "read committed"
    with sf() as db:  # committed without an explicit COMMIT
        assert db.get(RateLimitBucket, "k_autocommit") is not None
        db.query(RateLimitBucket).filter(RateLimitBucket.key_id == "k_autocommit").delete()
        db.commit()


@pytest.mark.skipif(not TEST_DB.startswith("postgresql"), reason="needs Postgres (CI)")
def test_concurrent_replicas_on_postgres():
    sf_a, sf_b = _factory(TEST_DB), _factory(TEST_DB)
    with sf_a() as db:
        db.query(RateLimitBucket).filter(RateLimitBucket.key_id == "k_conc").delete()
        db.commit()

    def clock() -> float:
        return 5000.0  # frozen: no refill during the test

    limiters = [PostgresTokenBucketLimiter(sf, clock=clock) for sf in (sf_a, sf_b)]
    results: list[bool] = []
    lock = threading.Lock()

    def worker(i: int) -> None:
        for _ in range(5):
            ok = limiters[i % 2].check("k_conc", per_min=10)[0]
            with lock:
                results.append(ok)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(results) == 40 and sum(results) == 10


class TestApiWithPostgresBackend:
    @pytest.fixture
    def settings(self, settings):
        settings.rate_limit_backend = "postgres"
        return settings

    def test_429_and_headers(self, client, auth, db, app):
        assert isinstance(app.state.limiter, PostgresTokenBucketLimiter)
        db.query(ApiKey).one().rate_limit_per_min = 2
        db.commit()
        r1 = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
        assert r1.headers["X-RateLimit-Remaining"] == "1"
        client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
        r3 = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
        assert r3.status_code == 429 and int(r3.headers["Retry-After"]) >= 1

    def test_unavailable_limiter_is_503_problem(self, client, auth, app, monkeypatch):
        def boom(*a, **k):
            raise OperationalError("x", {}, Exception("down"))

        monkeypatch.setattr(app.state.limiter, "_run", boom)
        r = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
        assert r.status_code == 503 and r.headers["Retry-After"] == "1"
        assert r.json()["type"].endswith("/rate_limiter_unavailable")
        assert r.headers["content-type"].startswith("application/problem+json")

    def test_hung_limiter_is_503_within_bound(self, client, auth, app):
        gate = _Gate()
        sf = app.state.session_factory
        app.state.limiter = PostgresTokenBucketLimiter(sf, clock=gate, timeout_s=0.2)
        start = time.monotonic()
        r = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
        assert time.monotonic() - start < 3
        assert r.status_code == 503 and r.json()["type"].endswith("/rate_limiter_unavailable")
        gate.release.set()
        app.state.limiter._pool.shutdown(wait=True)

    def test_request_connection_released_before_limiter(self, settings, tmp_path):
        # One-connection pool: the request session's connection (API-key lookup on a cache
        # miss) must be given back before the limiter asks for its own.
        from fastapi.testclient import TestClient

        from moderation_api.auth import generate_key
        from moderation_api.main import create_app

        settings.database_url = _file_url(tmp_path)
        settings.api_key_cache_seconds = 0
        app = create_app(settings)
        engine = create_engine(
            settings.database_url,
            poolclass=QueuePool,
            pool_size=1,
            max_overflow=0,
            pool_timeout=1,
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(engine)
        sf = make_session_factory(engine)
        app.state.session_factory = sf
        app.state.limiter = build_limiter(settings, sf)
        key, prefix, h = generate_key("test")
        from moderation_api.db.models import User

        with sf() as s:
            s.add(User(id="u_p", email="p@example.com"))
            s.add(
                ApiKey(
                    id="key_p",
                    user_id="u_p",
                    name="p",
                    environment="test",
                    prefix=prefix,
                    key_hash=h,
                )
            )
            s.commit()
        r = TestClient(app).post(
            "/v1/moderate/text", json={"text": "a"}, headers={"Authorization": f"Bearer {key}"}
        )
        assert r.status_code == 200, r.text


def test_timeout_default_is_five_seconds():
    assert Settings(_env_file=None).rate_limit_timeout_s == 5.0


def test_postgres_backend_opens_one_connection_at_startup(settings, tmp_path):
    sf = _factory(_file_url(tmp_path))
    seen: list[str] = []
    event.listen(sf.kw["bind"], "before_cursor_execute", lambda *a: seen.append(a[2]))
    settings.rate_limit_backend = "postgres"
    build_limiter(settings, sf)
    assert seen == ["SELECT 1"]


def test_startup_warmup_failure_only_logs_a_warning(settings, caplog):
    class _Bad:
        kw = {"bind": create_engine("sqlite+pysqlite:///:memory:")}

    sf = _Bad()
    sf.kw["bind"].dispose()

    def boom(*a, **k):
        raise OperationalError("SELECT secret", {"p": "raw user text"}, Exception("down"))

    sf.kw["bind"].connect = boom
    settings.rate_limit_backend = "postgres"
    with caplog.at_level("WARNING"):
        lim = build_limiter(settings, sf)
    assert isinstance(lim, PostgresTokenBucketLimiter)
    assert "warm-up failed" in caplog.text
    assert "raw user text" not in caplog.text and "secret" not in caplog.text
