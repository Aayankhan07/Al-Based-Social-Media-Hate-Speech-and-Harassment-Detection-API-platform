import pytest

from moderation_api.detectors.registry import DetectorRegistry
from moderation_api.detectors.stub import StubTextDetector


def test_registry_passes_device(monkeypatch, settings):
    seen = {}

    class Fake:
        name, version = "image", "fake"

        def __init__(self, path, **kw):
            seen.update(kw)

        def load(self):
            pass

        def health(self):
            return True

    monkeypatch.setattr("moderation_api.detectors.image_clip.ImageClipDetector", Fake)
    settings.image_detector = "clip"
    settings.image_device = "cuda"
    DetectorRegistry(settings).load_all()
    assert seen["device"] == "cuda"


def test_cuda_without_cuda_fails_at_load(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")  # load() imports it before the device check
    from moderation_api.detectors.image_clip import ImageClipDetector

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    d = ImageClipDetector(tmp_path, StubTextDetector(), device="cuda")
    with pytest.raises(RuntimeError, match="CUDA"):
        d.load()


def test_default_device_is_cpu(tmp_path):
    from moderation_api.detectors.image_clip import ImageClipDetector

    assert ImageClipDetector(tmp_path, StubTextDetector()).device == "cpu"


def test_inputs_are_moved_to_the_device(tmp_path):
    """Pixel and token tensors follow `device` (meta device records the move; no GPU needed)."""
    torch = pytest.importorskip("torch")
    from moderation_api.detectors.image_clip import ImageClipDetector

    d = ImageClipDetector(tmp_path, StubTextDetector(), device="meta")

    class Proc:
        def __call__(self, images, return_tensors):
            return {"pixel_values": torch.zeros(1, 3, 2, 2)}

    d.proc = Proc()
    assert d._pixels(object()).device.type == "meta"
