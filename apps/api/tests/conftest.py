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
    return Settings(_env_file=None, env="test", text_detector="stub", database_url=TEST_DB)


@pytest.fixture
def app(settings):
    app = create_app(settings)
    Base.metadata.drop_all(app.state.engine)
    Base.metadata.create_all(app.state.engine)
    yield app
    Base.metadata.drop_all(app.state.engine)


@pytest.fixture
def db(app) -> Session:
    s = app.state.session_factory()
    yield s
    s.close()


@pytest.fixture
def client(app):
    return TestClient(app)
