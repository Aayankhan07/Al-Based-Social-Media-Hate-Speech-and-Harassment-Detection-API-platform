import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from moderation_api.db.base import Base
from moderation_api.db.models import ModelVersion
from moderation_api.main import create_app
from moderation_api.settings import Settings


def _db(tmp_path, rows) -> str:
    url = f"sqlite:///{(tmp_path / 'enforce.sqlite').as_posix()}"
    eng = create_engine(url)
    Base.metadata.create_all(eng)
    with Session(eng) as s:
        s.add_all(rows)
        s.commit()
    eng.dispose()
    return url


def _settings(url, **kw) -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        text_detector="stub",
        database_url=url,
        enforce_active_version=True,
        **kw,
    )


def _mv(version, status, detector="text"):
    return ModelVersion(
        id=f"mv_{version}", detector=detector, version=version, artifact_uri="x", status=status
    )


def test_refuses_without_an_active_row(tmp_path):
    with pytest.raises(RuntimeError, match="no active text version"):
        create_app(_settings(_db(tmp_path, [])))


def test_refuses_when_loaded_artifact_is_not_active(tmp_path):
    url = _db(tmp_path, [_mv("text-other", "active"), _mv("text-stub-0.0.1", "retired")])
    with pytest.raises(RuntimeError, match="text-stub-0.0.1 is not the active version text-other"):
        create_app(_settings(url))


def test_shadow_artifact_must_be_in_shadow_status(tmp_path):
    url = _db(tmp_path, [_mv("text-stub-0.0.1", "active")])
    with pytest.raises(RuntimeError, match="shadow text artifact text-stub-shadow-0.0.2"):
        create_app(_settings(url, shadow_text_detector="stub"))


def test_starts_when_versions_match(tmp_path):
    url = _db(tmp_path, [_mv("text-stub-0.0.1", "active"), _mv("text-stub-shadow-0.0.2", "shadow")])
    app = create_app(_settings(url, shadow_text_detector="stub"))
    assert TestClient(app).get("/health").status_code == 200


def test_not_enforced_by_default(tmp_path):
    url = _db(tmp_path, [])
    create_app(Settings(_env_file=None, env="test", text_detector="stub", database_url=url))


def test_enforced_start_skips_a_remote_detector_that_is_down(tmp_path, monkeypatch, caplog):
    import httpx

    down = httpx.Client(
        base_url="http://image-detector:8001",
        transport=httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(httpx.ConnectError("x", request=request))
        ),
    )
    monkeypatch.setattr("moderation_api.detectors.http._make_client", lambda url, t: down)
    url = _db(tmp_path, [_mv("text-stub-0.0.1", "active")])
    app = create_app(_settings(url, image_detector_url="http://image-detector:8001"))
    assert app.state.registry.versions()["image"] == ""
    assert "image" in caplog.text and "unknown" in caplog.text


def test_enforced_start_checks_a_remote_detector_that_is_up(tmp_path, monkeypatch):
    import httpx

    def up(request):
        return httpx.Response(
            200, json={"status": "ok", "detector": "image", "version": "image-x", "device": "cpu"}
        )

    client = httpx.Client(base_url="http://image-detector:8001", transport=httpx.MockTransport(up))
    monkeypatch.setattr("moderation_api.detectors.http._make_client", lambda url, t: client)
    url = _db(tmp_path, [_mv("text-stub-0.0.1", "active")])
    with pytest.raises(RuntimeError, match="no active image version"):
        create_app(_settings(url, image_detector_url="http://image-detector:8001"))


def test_local_detector_with_empty_version_still_blocks_start(tmp_path, monkeypatch):
    from moderation_api.detectors.stub import StubTextDetector

    monkeypatch.setattr(StubTextDetector, "version", "")
    url = _db(tmp_path, [_mv("text-stub-0.0.1", "active")])
    with pytest.raises(RuntimeError, match="not the active version"):
        create_app(_settings(url))
