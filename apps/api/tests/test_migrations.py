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
