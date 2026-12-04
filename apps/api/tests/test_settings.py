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
