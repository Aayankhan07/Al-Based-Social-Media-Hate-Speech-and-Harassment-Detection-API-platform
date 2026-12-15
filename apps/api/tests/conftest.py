import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from moderation_api.db.base import Base
from moderation_api.main import create_app
from moderation_api.settings import Settings

TEST_DB = os.environ.get("TEST_DATABASE_URL", "sqlite+pysqlite:///:memory:")


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        text_detector="stub",
        database_url=TEST_DB,
        review_sample_rate=0.0,
    )


@pytest.fixture
def app(settings):
    app = create_app(settings)
    Base.metadata.drop_all(app.state.engine)
    Base.metadata.create_all(app.state.engine)
    yield app
    Base.metadata.drop_all(app.state.engine)
    app.state.engine.dispose()


@pytest.fixture
def db(app) -> Session:
    s = app.state.session_factory()
    yield s
    s.close()


@pytest.fixture
def client(app):
    return TestClient(app)


@pytest.fixture
def api_key(db) -> str:
    from moderation_api.auth import generate_key
    from moderation_api.db.models import ApiKey, User

    key, prefix, h = generate_key("test")
    db.add(User(id="u_test", email="t@example.com"))
    db.add(
        ApiKey(
            id="key_test",
            user_id="u_test",
            name="t",
            environment="test",
            prefix=prefix,
            key_hash=h,
        )
    )
    db.commit()
    return key


@pytest.fixture
def auth(api_key) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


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
