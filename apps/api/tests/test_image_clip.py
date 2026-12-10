import io

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
PIL = pytest.importorskip("PIL.Image")

from moderation_api.detectors.base import DetectorInput  # noqa: E402
from moderation_api.detectors.image_clip import ImageClipDetector, _Head  # noqa: E402
from moderation_api.detectors.image_utils import InvalidImage  # noqa: E402
from moderation_api.detectors.stub import StubTextDetector  # noqa: E402


class _Tok:
    def __call__(self, texts, **kw):
        ids = torch.tensor([[1 + (len(t) % 90), 2, 3] for t in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _png(color="red") -> bytes:
    buf = io.BytesIO()
    PIL.new("RGB", (64, 48), color).save(buf, format="PNG")
    return buf.getvalue()


def _fake_ocr(img):
    # easyocr format: (four corner points, text, confidence)
    return [([[4, 4], [30, 4], [30, 14], [4, 14]], "stubhate", 0.9)]


@pytest.fixture
def detector():
    torch.manual_seed(0)
    cfg = transformers.CLIPConfig(
        text_config={
            "vocab_size": 99,
            "hidden_size": 32,
            "intermediate_size": 37,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "max_position_embeddings": 77,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 37,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "image_size": 32,
            "patch_size": 8,
        },
        projection_dim=16,
    )
    proc = transformers.CLIPImageProcessor(
        size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}
    )
    head = _Head(16, 8)
    text = StubTextDetector()
    text.load()
    return ImageClipDetector.from_components(
        text_detector=text,
        clip=transformers.CLIPModel(cfg).eval(),
        image_processor=proc,
        tokenizer=_Tok(),
        head=head.eval(),
        cfg={
            "alpha": 0.5,
            "labels": ["hate", "offensive", "harassment", "neutral"],
            "ocr_max_side": 1024,
        },
        version="image-clip-test",
        ocr=_fake_ocr,
    )


def test_predict_fuses_text_branch_and_defers(detector):
    out = detector.predict(DetectorInput(image=_png(), caption="look"))
    assert out.model_version == "image-clip-test"
    assert out.extra["ocr_text"] == "stubhate"
    assert out.extra["text"] == "stubhate look"
    assert abs(sum(out.scores.values()) - 1) < 1e-6
    # stub text says hate with 0.9; alpha 0.5 → hate gets at least 0.45
    assert out.scores["hate"] >= 0.45
    assert out.label == "hate"
    assert out.explanation.method == "pending"


def test_explain_gives_spans_and_regions(detector):
    inp = DetectorInput(image=_png(), caption="look")
    out = detector.predict(inp)
    expl = detector.explain(inp, out)
    assert expl.method == "occlusion+gradcam"
    assert expl.spans and expl.spans[0].text == "stubhate"
    assert 1 <= len(expl.regions) <= 4  # ≤ 3 Grad-CAM boxes + OCR word box(es)
    assert all(0 <= r.x <= 1 and 0 <= r.w <= 1 for r in expl.regions)


def test_corrupt_image_raises(detector):
    with pytest.raises(InvalidImage):
        detector.predict(DetectorInput(image=b"\x89PNG\r\n\x1a\nnot really"))


def test_explain_leaves_no_param_grads(detector):
    inp = DetectorInput(image=_png(), caption="look")
    out = detector.predict(inp)
    expl = detector.explain(inp, out)
    assert expl.regions
    for m in (detector.clip, detector.head):
        assert all(p.grad is None for p in m.parameters())


def test_features_rejects_unprojected_pooler_output(detector):
    from types import SimpleNamespace

    from moderation_api.detectors.image_clip import _features

    bad = SimpleNamespace(pooler_output=torch.zeros(1, 32))  # hidden 32 != projection 16
    with pytest.raises(TypeError):
        _features(bad, detector.clip)
    ok = SimpleNamespace(pooler_output=torch.zeros(1, 16))
    assert _features(ok, detector.clip).shape[-1] == 16


def test_oversized_image_is_invalid(detector):
    buf = io.BytesIO()
    PIL.new("1", (8000, 6000)).save(buf, format="PNG")  # 48 MP, a few KB
    with pytest.raises(InvalidImage):
        detector._decode(buf.getvalue())


def test_decompression_bomb_is_invalid(detector, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    with pytest.raises(InvalidImage):
        detector._decode(_png())  # 64x48 = 3072 px > 2 * 1000


def test_exif_orientation_is_applied(detector):
    from PIL import Image

    im = PIL.new("RGB", (64, 32), "red")
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    assert detector._decode(buf.getvalue()).size == (32, 64)
