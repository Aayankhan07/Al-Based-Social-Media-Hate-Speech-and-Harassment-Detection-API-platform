import pytest
from fastapi.testclient import TestClient

from moderation_api.main import create_app
from moderation_api.settings import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, env="test", text_detector="stub")


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    return TestClient(app)
