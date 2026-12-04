import os

import pytest

from moderation_api.detectors.base import DetectorInput

ART = os.environ.get("TINY_TEXT_ARTIFACT")
pytestmark = pytest.mark.skipif(not ART, reason="TINY_TEXT_ARTIFACT not set")


def _detector(**kw):
    from moderation_api.detectors.text_onnx import OnnxTextDetector

    d = OnnxTextDetector(ART, **kw)
    d.load()
    return d


def test_onnx_detector_contract():
    d = _detector()
    assert d.health() and d.version == "text-tiny-2026.12.05-0000"
    out = d.predict(DetectorInput(text="some words here", normalized_text="some words here"))
    assert set(out.scores) == {"hate", "offensive", "harassment", "neutral"}
    assert abs(sum(out.scores.values()) - 1) < 1e-3
    assert out.label == max(out.scores, key=out.scores.get)
    assert out.model_version == d.version


def test_onnx_batch_mixed_lengths():
    d = _detector()
    texts = ["a", "a much longer sentence with quite a few more tokens than the first one"]
    outs = d.predict_batch([DetectorInput(text=t, normalized_text=t) for t in texts])
    assert len(outs) == 2
    for o in outs:
        assert o.explanation.method in ("none", "occlusion")
        for s in o.explanation.spans:
            assert texts[outs.index(o)][s.start : s.end] == s.text


def test_onnx_fp32_model_file():
    d = _detector(model_file="model.fp32.onnx")
    assert d.predict(DetectorInput(text="x", normalized_text="x")).model_version


def test_registry_loads_onnx():
    from moderation_api.detectors.registry import DetectorRegistry
    from moderation_api.settings import Settings

    reg = DetectorRegistry(Settings(_env_file=None, text_detector="onnx", text_model_path=ART))
    reg.load_all()
    assert reg.health()["text"] == "ok"


def test_missing_artifact_raises(tmp_path):
    from moderation_api.detectors.text_onnx import OnnxTextDetector

    with pytest.raises(FileNotFoundError):
        OnnxTextDetector(str(tmp_path)).load()
