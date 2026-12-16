"""Image/meme detector: easyocr text + CLIP fusion head, fused with the text detector.

torch, transformers, easyocr and PIL are imported lazily so the API runs without them
when IMAGE_DETECTOR is not "clip".
"""

import io
import json
import os
from pathlib import Path

import numpy as np

from moderation_api.detectors.base import (
    LABELS,
    DetectorInput,
    DetectorOutput,
    Explanation,
)
from moderation_api.detectors.image_utils import (
    InvalidImage,
    OcrWord,
    cam_to_regions,
    crop_to_full,
    drop_unsure,
    fuse_scores,
    join_text,
    ocr_size,
    regions_for_spans,
    text_share,
    two_script_ocr,
)
from moderation_api.normalize import normalize

MAX_PIXELS = 40_000_000


def _head_class():
    from torch import nn

    class Head(nn.Module):
        # Same layout as ml/moderation_ml/image/fusion.py FusionHead, so state dicts load.
        def __init__(self, dim: int, hidden: int = 512, n_labels: int = 4):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(3 * dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, n_labels)
            )

        def forward(self, img, txt):
            import torch

            return self.net(torch.cat([img, txt, img * txt], dim=-1))

    return Head


def _Head(dim: int, hidden: int = 512):  # noqa: N802  (factory used by tests)
    return _head_class()(dim, hidden)


def _features(out, clip=None):
    import torch

    if isinstance(out, torch.Tensor):
        return out
    for name in ("image_embeds", "text_embeds"):
        v = getattr(out, name, None)
        if v is not None:
            return v
    v = getattr(out, "pooler_output", None)
    if v is not None:
        # Newer transformers may return the unprojected pooled output; refuse to use it silently.
        dim = clip.config.projection_dim if clip is not None else None
        if dim is None or v.shape[-1] != dim:
            raise TypeError("CLIP returned an unprojected pooler_output")
        return v
    raise TypeError(f"unexpected CLIP output {type(out).__name__}")


class ImageClipDetector:
    name = "image"

    def __init__(
        self,
        path,
        text_detector,
        threads=2,
        defer_explanations=True,
        ocr=None,
        device="cpu",
        detect_language=None,
    ):
        self.path = Path(path)
        self.text = text_detector
        self.threads = threads
        self.defer = defer_explanations
        self._ocr = ocr
        self.device = device
        self.detect_language = detect_language
        self.version = ""
        self.clip = None

    @classmethod
    def from_components(
        cls,
        *,
        text_detector,
        clip,
        image_processor,
        tokenizer,
        head,
        cfg,
        version,
        ocr,
        defer_explanations=True,
    ):
        d = cls(".", text_detector, defer_explanations=defer_explanations, ocr=ocr)
        d.clip, d.proc, d.tok, d.head, d.cfg, d.version = (
            clip,
            image_processor,
            tokenizer,
            head,
            cfg,
            version,
        )
        d.clip.requires_grad_(False)
        d.head.requires_grad_(False)
        return d

    def load(self) -> None:
        import torch
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

        torch.set_num_threads(self.threads)
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"IMAGE_DEVICE={self.device} but CUDA is not available")
        self.cfg = json.loads((self.path / "config.json").read_text())
        self.version = (self.path / "version.txt").read_text().strip()
        clip_dir = self.path / "clip"
        self.clip = CLIPModel.from_pretrained(clip_dir).eval().to(self.device)
        self.proc = CLIPImageProcessor.from_pretrained(clip_dir)
        self.tok = CLIPTokenizerFast.from_pretrained(clip_dir)
        self.head = _Head(self.cfg["dim"], self.cfg["hidden"])
        self.head.load_state_dict(
            torch.load(self.path / "fusion_head.pt", map_location=self.device, weights_only=True)
        )
        self.head.eval()
        self.head.to(self.device)
        self.clip.requires_grad_(False)
        self.head.requires_grad_(False)
        if self._ocr is None:
            import easyocr

            opts = {
                "gpu": self.device.startswith("cuda"),
                "model_storage_directory": os.environ.get("EASYOCR_MODULE_PATH"),
                "download_enabled": os.environ.get("EASYOCR_MODULE_PATH") is None,
                "verbose": False,
            }
            langs = self.cfg["ocr_langs"]
            # DECISION: one easyocr Reader for ["ur", "en"] uses the Arabic-script model for
            # every box and turns English meme text into junk. Read with the Latin model and,
            # for Urdu, a second recogniser on the same boxes; keep the right script per box.
            latin = easyocr.Reader([x for x in langs if x != "ur"] or ["en"], **opts)
            urdu = easyocr.Reader(["ur"], detector=False, **opts) if "ur" in langs else None
            # DECISION: detect text on a 640 px canvas (easyocr default 2560): about 1.5 s
            # faster per meme on a 2-core CPU with the same reads on Hateful Memes samples.
            self._ocr = two_script_ocr(latin, urdu, self.cfg.get("ocr_canvas_size", 640))
        self._text_emb("")  # warm the fast tokenizer once (avoids a first-call race)

    def health(self) -> bool:
        return self.clip is not None

    # --- pieces ---------------------------------------------------------------------------
    def _decode(self, data: bytes):
        import warnings

        from PIL import Image, ImageOps, UnidentifiedImageError

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                img = Image.open(io.BytesIO(data))
                # DECISION: refuse images over 40 MP before decoding any pixels.
                if img.width * img.height > MAX_PIXELS:
                    raise InvalidImage(f"image too large: {img.width}x{img.height}")
                img.load()
                img = ImageOps.exif_transpose(img)
        except InvalidImage:
            raise
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            OSError,
            ValueError,
        ) as e:
            raise InvalidImage(str(e)) from e
        return img.convert("RGB")

    def _ocr_words(self, img) -> list[OcrWord]:
        size = ocr_size(
            img.size,
            max_side=self.cfg.get("ocr_max_side", 1024),
            min_side=self.cfg.get("ocr_min_side", 0),
        )
        resized = img.resize(size) if size != img.size else img
        w, h = size
        words: list[OcrWord] = []
        for box, text, conf in self._ocr(np.array(resized)):
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            for token in str(text).split():
                words.append(
                    OcrWord(
                        token,
                        min(xs) / w,
                        min(ys) / h,
                        (max(xs) - min(xs)) / w,
                        (max(ys) - min(ys)) / h,
                        float(conf),
                    )
                )
        return drop_unsure(words, self.cfg.get("ocr_min_conf", 0.0))

    def _text_emb(self, text: str):
        import torch

        enc = self.tok([text], padding=True, truncation=True, max_length=77, return_tensors="pt")
        with torch.no_grad():
            t = _features(
                self.clip.get_text_features(
                    input_ids=enc["input_ids"].to(self.device),
                    attention_mask=enc["attention_mask"].to(self.device),
                ),
                self.clip,
            )
        return torch.nn.functional.normalize(t, dim=-1)

    def _pixels(self, img):
        return self.proc(images=[img], return_tensors="pt")["pixel_values"].to(self.device)

    # --- Detector -------------------------------------------------------------------------
    def predict(self, inp: DetectorInput) -> DetectorOutput:
        import torch

        img = self._decode(inp.image or b"")
        words = self._ocr_words(img)
        ocr_text = " ".join(w.text for w in words)
        text, offsets = join_text(words, inp.caption)
        with torch.no_grad():
            i_emb = torch.nn.functional.normalize(
                _features(self.clip.get_image_features(pixel_values=self._pixels(img)), self.clip),
                dim=-1,
            )
            logits = self.head(i_emb, self._text_emb(text)) / self.cfg.get("temperature", 1.0)
            head_p = torch.softmax(logits, dim=-1)[0].tolist()
        head_scores = dict(zip(self.cfg["labels"], head_p, strict=True))
        text_out, language = None, inp.language
        if text.strip():
            normalized = normalize(text)
            if language is None and self.detect_language is not None:
                language = self.detect_language(normalized)
            text_out = self.text.predict(
                DetectorInput(text=text, normalized_text=normalized, language=inp.language)
            )
        scores = fuse_scores(
            text_out.scores if text_out else None, head_scores, text_share(self.cfg, language)
        )
        label = max(LABELS, key=lambda k: scores[k])
        targets = text_out.target_groups if (text_out and label != "neutral") else []
        out = DetectorOutput(
            label=label,
            scores=scores,
            target_groups=targets,
            explanation=Explanation(method="none", normalized_text=normalize(text)),
            model_version=self.version,
            language=inp.language,
            extra={
                "ocr_text": ocr_text,
                "text": text,
                "text_label": text_out.label if text_out else None,
                "ocr_words": [w.__dict__ for w in words],
                "offsets": offsets,
            },
        )
        if label != "neutral":
            if self.defer:
                out.explanation = Explanation(method="pending", normalized_text=normalize(text))
            else:
                out.explanation = self.explain(inp, out)
        return out

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        return [self.predict(i) for i in inps]

    def explain(self, inp: DetectorInput, out: DetectorOutput) -> Explanation:
        text = out.extra.get("text", "")
        if out.label == "neutral":
            return Explanation(method="none", normalized_text=normalize(text))
        spans = []
        if text.strip():
            t_inp = DetectorInput(text=text, normalized_text=normalize(text), language=inp.language)
            explain = getattr(self.text, "explain", None)
            spans = (explain(t_inp, out) if explain else self.text.predict(t_inp).explanation).spans
        words = [OcrWord(**w) for w in out.extra.get("ocr_words", [])]
        offsets = [tuple(o) for o in out.extra.get("offsets", [])]
        img = self._decode(inp.image or b"")
        cam = self._gradcam(img, text, self.cfg["labels"].index(out.label))
        # Grad-CAM boxes are fractions of CLIP's centre crop; the contract uses the full image.
        regions = [crop_to_full(r, *img.size) for r in cam_to_regions(cam)]
        regions += regions_for_spans(words, offsets, spans)
        return Explanation(
            method="occlusion+gradcam",
            spans=spans,
            regions=regions,
            normalized_text=normalize(text),
        )

    def _gradcam(self, img, text: str, label_idx: int) -> np.ndarray:
        """Grad-CAM over the input of the last vision layer, for the head's label logit."""
        import torch

        # Params are frozen, so make the input require grad to force a graph.
        px = self._pixels(img).requires_grad_(True)
        with torch.enable_grad():
            vis = self.clip.vision_model(pixel_values=px, output_hidden_states=True)
            acts = vis.hidden_states[-2]
            i_emb = torch.nn.functional.normalize(
                self.clip.visual_projection(vis.pooler_output), dim=-1
            )
            logit = self.head(i_emb, self._text_emb(text))[0, label_idx]
            (grad,) = torch.autograd.grad(logit, acts)  # no param .grad is touched
        a, g = acts[0, 1:].detach(), grad[0, 1:]
        cam = torch.relu((a * g.mean(0)).sum(-1)).cpu().numpy()
        side = int(round(len(cam) ** 0.5))
        return cam.reshape(side, side)
