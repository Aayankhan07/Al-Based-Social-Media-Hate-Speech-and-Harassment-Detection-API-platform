"""Frozen CLIP image/text embeddings for meme records, cached to .npz."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from moderation_ml.image.memes import MemeRecord


def _features(out) -> torch.Tensor:
    # transformers versions differ: get_*_features returns a tensor or an output object.
    if isinstance(out, torch.Tensor):
        return out
    for name in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, name, None)
        if v is not None:
            return v
    raise TypeError(f"unexpected CLIP output {type(out).__name__}")


def _norm(t: torch.Tensor) -> np.ndarray:
    return torch.nn.functional.normalize(t, dim=-1).float().numpy()


class ClipEncoder:
    def __init__(self, model, image_processor, tokenizer) -> None:
        self.model = model.eval()
        self.proc = image_processor
        self.tok = tokenizer
        self.name = type(self).__name__  # from_pretrained sets the model name/dir

    @classmethod
    def from_pretrained(cls, name_or_dir: str | Path) -> "ClipEncoder":
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

        enc = cls(
            CLIPModel.from_pretrained(name_or_dir),
            CLIPImageProcessor.from_pretrained(name_or_dir),
            CLIPTokenizerFast.from_pretrained(name_or_dir),
        )
        enc.name = str(name_or_dir)
        return enc

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        px = self.proc(images=images, return_tensors="pt")["pixel_values"]
        with torch.no_grad():
            return _norm(_features(self.model.get_image_features(pixel_values=px)))

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        with torch.no_grad():
            return _norm(
                _features(
                    self.model.get_text_features(
                        input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                    )
                )
            )

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir)
        self.proc.save_pretrained(out_dir)
        self.tok.save_pretrained(out_dir)


def _fingerprint(recs: list[MemeRecord], encoder) -> str:
    h = hashlib.sha256()
    h.update(str(getattr(encoder, "name", type(encoder).__name__)).encode())
    for r in recs:
        h.update(f"{r.image}\x1f{r.text}\x1e".encode())
    return h.hexdigest()


def embed_records(
    recs: list[MemeRecord], data_root: Path, encoder, batch: int = 32, cache: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.array([r.id for r in recs])
    fp = _fingerprint(recs, encoder)
    if cache is not None and cache.exists():
        z = np.load(cache, allow_pickle=False)
        if "fp" in z.files and str(z["fp"]) == fp and np.array_equal(z["ids"], ids):
            return z["img"], z["txt"]
    imgs, txts = [], []
    for s in range(0, len(recs), batch):
        chunk = recs[s : s + batch]
        images = [Image.open(data_root / r.image).convert("RGB") for r in chunk]
        imgs.append(encoder.encode_images(images))
        txts.append(encoder.encode_texts([r.text for r in chunk]))
    img, txt = np.concatenate(imgs), np.concatenate(txts)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, ids=ids, img=img, txt=txt, fp=np.array(fp))
    return img, txt
