import pytest

from moderation_api.settings import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.text_detector == "stub"
    assert s.rate_limit_default_per_min == 60
    assert s.max_text_chars == 10000
    assert s.require_detectors == "text"


def test_env_override(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_DEFAULT_PER_MIN", "5")
    assert Settings(_env_file=None).rate_limit_default_per_min == 5


def test_plain_postgres_url_uses_psycopg_driver(monkeypatch):
    # Supabase hands out postgresql:// (and some tools postgres://); only psycopg3 is installed.
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p%40x@host:5432/db")
    assert Settings(_env_file=None).database_url == "postgresql+psycopg://u:p%40x@host:5432/db"
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@host/db")
    assert Settings(_env_file=None).database_url == "postgresql+psycopg://u:p@host/db"
    monkeypatch.setenv("DATABASE_URL", "sqlite:///x.db")
    assert Settings(_env_file=None).database_url == "sqlite:///x.db"


@pytest.mark.parametrize(
    "given,expected",
    [("cpu", "cpu"), ("CUDA", "cuda"), (" cuda:1 ", "cuda:1"), ("cuda:0", "cuda:0")],
)
def test_image_device_accepts_cpu_and_cuda(given, expected):
    assert Settings(_env_file=None, image_device=given).image_device == expected


@pytest.mark.parametrize("bad", ["gpu", "cuda:", "cuda:x", "mps", "", "cuda:-1"])
def test_image_device_rejects_anything_else(bad):
    with pytest.raises(ValueError, match="IMAGE_DEVICE"):
        Settings(_env_file=None, image_device=bad)
