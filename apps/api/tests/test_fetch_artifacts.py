import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "fetch_artifacts", Path(__file__).parents[1] / "scripts" / "fetch_artifacts.py"
)
fa = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fa)


def test_skips_when_model_present(tmp_path):
    (tmp_path / "text").mkdir()
    (tmp_path / "text" / "model.onnx").write_bytes(b"x")
    calls = []
    env = {
        "TEXT_DETECTOR": "onnx",
        "TEXT_MODEL_PATH": str(tmp_path / "text"),
        "HF_MODEL_REPO": "o/r",
    }
    assert fa.fetch(env, download=lambda **kw: calls.append(kw)) == "present"
    assert calls == []


def test_skips_for_stub_detector(tmp_path):
    assert fa.fetch({"TEXT_DETECTOR": "stub"}, download=lambda **kw: 1 / 0) == "not-needed"


def test_downloads_text_and_langid(tmp_path):
    calls = []
    env = {
        "TEXT_DETECTOR": "onnx",
        "TEXT_MODEL_PATH": str(tmp_path / "artifacts" / "text"),
        "HF_MODEL_REPO": "org/moderation-artifacts",
        "HF_TOKEN": "hf_x",
    }
    assert fa.fetch(env, download=lambda **kw: calls.append(kw)) == "downloaded"
    kw = calls[0]
    assert kw["repo_id"] == "org/moderation-artifacts" and kw["token"] == "hf_x"
    assert kw["local_dir"] == str(tmp_path / "artifacts")
    assert set(kw["allow_patterns"]) == {"text/*", "text/**", "langid/*"}


def test_missing_repo_fails_loudly(tmp_path):
    env = {"TEXT_DETECTOR": "onnx", "TEXT_MODEL_PATH": str(tmp_path / "text")}
    try:
        fa.fetch(env, download=lambda **kw: None)
    except SystemExit as e:
        assert "HF_MODEL_REPO" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_fetches_image_artifacts_when_clip(tmp_path):
    calls = []
    env = {
        "TEXT_DETECTOR": "stub",
        "IMAGE_DETECTOR": "clip",
        "IMAGE_MODEL_PATH": str(tmp_path / "image"),
        "HF_MODEL_REPO": "org/repo",
    }
    assert fa.fetch(env, download=lambda **kw: calls.append(kw)) == "downloaded"
    assert "image/*" in calls[0]["allow_patterns"]
    assert "text/*" not in calls[0]["allow_patterns"]
    (tmp_path / "image").mkdir()
    (tmp_path / "image" / "fusion_head.pt").write_bytes(b"x")
    assert fa.fetch(env, download=lambda **kw: calls.append(kw)) == "present"


def test_downloads_shadow_text(tmp_path):
    text_dir = tmp_path / "artifacts" / "text"
    text_dir.mkdir(parents=True)
    (text_dir / "model.onnx").write_bytes(b"x")
    calls = []
    env = {
        "TEXT_DETECTOR": "onnx",
        "TEXT_MODEL_PATH": str(text_dir),
        "SHADOW_TEXT_DETECTOR": "onnx",
        "SHADOW_TEXT_MODEL_PATH": str(tmp_path / "artifacts" / "text-shadow"),
        "HF_MODEL_REPO": "o/r",
    }
    assert fa.fetch(env, download=lambda **kw: calls.append(kw)) == "downloaded"
    assert set(calls[0]["allow_patterns"]) == {"text-shadow/*", "text-shadow/**"}
    assert calls[0]["local_dir"] == str(tmp_path / "artifacts")
