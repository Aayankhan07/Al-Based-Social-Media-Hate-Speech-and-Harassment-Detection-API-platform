import numpy as np
import pytest
import torch
from PIL import Image
from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel

from moderation_ml.image.clip_embed import ClipEncoder, embed_records
from moderation_ml.image.memes import MemeRecord


class _Tok:
    """Stands in for CLIPTokenizerFast (no vocab files needed offline)."""

    def __call__(self, texts, **kw):
        ids = torch.tensor([[1 + (len(t) % 90), 2, 3] for t in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def tiny_encoder() -> ClipEncoder:
    torch.manual_seed(0)
    cfg = CLIPConfig(
        text_config={
            "vocab_size": 99,
            "hidden_size": 32,
            "intermediate_size": 37,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "max_position_embeddings": 77,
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
    proc = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
    return ClipEncoder(CLIPModel(cfg).eval(), proc, _Tok())


def test_encoder_shapes_and_norm():
    enc = tiny_encoder()
    imgs = [Image.new("RGB", (40, 30), c) for c in ("red", "blue")]
    e_img = enc.encode_images(imgs)
    e_txt = enc.encode_texts(["hello", ""])
    assert e_img.shape == (2, 16) and e_txt.shape == (2, 16)
    assert e_img.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(e_img, axis=1), 1.0, atol=1e-5)


def test_embed_records_uses_cache(tmp_path):
    (tmp_path / "d").mkdir()
    recs = []
    for i, c in enumerate(["red", "green", "blue"]):
        Image.new("RGB", (32, 32), c).save(tmp_path / "d" / f"{i}.png")
        recs.append(
            MemeRecord(id=f"d:{i}", dataset="d", image=f"d/{i}.png", text=c, label="neutral")
        )
    enc = tiny_encoder()
    cache = tmp_path / "emb.npz"
    img, txt = embed_records(recs, tmp_path, enc, batch=2, cache=cache)
    assert img.shape == (3, 16) and cache.exists()
    assert img.dtype == np.float32

    class Boom:
        name = "ClipEncoder"  # same identity as the encoder that wrote the cache

        def encode_images(self, _):
            raise AssertionError("cache not used")

        encode_texts = encode_images

    img2, txt2 = embed_records(recs, tmp_path, Boom(), cache=cache)
    assert img2.dtype == np.float32 and txt2.dtype == np.float32
    np.testing.assert_array_equal(img, img2)
    np.testing.assert_array_equal(txt, txt2)

    # A changed record text or encoder identity invalidates the cache.
    recs[0].text = "changed"
    with pytest.raises(AssertionError, match="cache not used"):
        embed_records(recs, tmp_path, Boom(), cache=cache)
    recs[0].text = "red"
    Boom.name = "other-model"
    with pytest.raises(AssertionError, match="cache not used"):
        embed_records(recs, tmp_path, Boom(), cache=cache)
