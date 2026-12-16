"""Image helpers with no torch/PIL dependency, so the API and its tests run without them."""

import re
from collections import deque
from dataclasses import dataclass

import numpy as np

from moderation_api.detectors.base import LABELS, Region, Span


class InvalidImage(ValueError):
    pass


def sniff_image_type(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def fuse_scores(text: dict | None, head: dict, alpha: float) -> dict[str, float]:
    if text is None:
        mixed = {k: float(head[k]) for k in LABELS}
    else:
        mixed = {k: alpha * float(text[k]) + (1 - alpha) * float(head[k]) for k in LABELS}
    total = sum(mixed.values()) or 1.0
    return {k: v / total for k, v in mixed.items()}


@dataclass
class OcrWord:
    text: str
    x: float
    y: float
    w: float
    h: float
    conf: float


_ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")


def _is_urdu_script(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(bool(_ARABIC.match(c)) for c in letters) / len(letters) >= 0.5


# A Latin read below this confidence is retried with the Urdu (Arabic-script) recogniser.
LATIN_SURE = 0.5


def pick_ocr_lines(latin: list, urdu: list) -> list:
    """Merges easyocr results of the Latin (English) and Arabic-script (Urdu) recognisers for
    the same boxes. The Arabic-script model turns English into Arabic-letter junk at low
    confidence, so its read wins only if it is Urdu script and more confident than the Latin."""
    key = lambda box: tuple(tuple(round(float(v)) for v in p) for p in box)  # noqa: E731
    ur_by_box = {key(b): (b, t, c) for b, t, c in urdu}
    out = []
    for b, t, c in latin:
        u = ur_by_box.get(key(b))
        better = u is not None and _is_urdu_script(u[1]) and float(u[2]) > float(c)
        out.append(u if better else (b, t, c))
    return out


def two_script_ocr(latin_reader, urdu_reader, canvas_size: int = 2560):
    """OCR callable in easyocr's `readtext` format. Text boxes are detected once and read by
    the fast Latin recogniser; only boxes it reads with confidence below `LATIN_SURE` are
    re-read by the (slow) Urdu recogniser, and `pick_ocr_lines` keeps the better read.
    Detection dominates the cost on CPU; a smaller `canvas_size` makes it faster."""

    def ocr(img):
        horizontal, free = latin_reader.detect(img, canvas_size=canvas_size)
        latin = latin_reader.recognize(img, horizontal_list=horizontal[0], free_list=free[0])
        if urdu_reader is None:
            return latin
        unsure = [b for b, _, c in latin if float(c) < LATIN_SURE]
        if not unsure:
            return latin
        # Upright boxes go back as [x_min, x_max, y_min, y_max]; tilted ones (float corners)
        # must stay quadrilaterals.
        upright = [b for b in unsure if b[0][1] == b[1][1] and b[0][0] == b[3][0]]
        urdu = urdu_reader.recognize(
            img,
            horizontal_list=[
                [int(b[0][0]), int(b[1][0]), int(b[0][1]), int(b[2][1])] for b in upright
            ],
            free_list=[b for b in unsure if b not in upright],
        )
        return pick_ocr_lines(latin, urdu)

    return ocr


def drop_unsure(words: list[OcrWord], min_conf: float) -> list[OcrWord]:
    return [w for w in words if w.conf >= min_conf]


def ocr_size(size: tuple[int, int], *, max_side: int, min_side: int) -> tuple[int, int]:
    """Size to run OCR at: the longest side is brought into [min_side, max_side]."""
    longest = max(size)
    scale = min(max_side, max(min_side, longest)) / longest
    if scale == 1:
        return size
    return max(1, round(size[0] * scale)), max(1, round(size[1] * scale))


def text_share(cfg: dict, language: str | None) -> float:
    """Weight of the text model in the fused scores. CLIP's text tower is English, so the artifact
    can give the text model a larger share for Urdu and Roman Urdu (`alpha_by_language`)."""
    return float(cfg.get("alpha_by_language", {}).get(language, cfg["alpha"]))


def join_text(words: list[OcrWord], caption: str | None) -> tuple[str, list[tuple[int, int]]]:
    """Text the text detector sees: OCR words, then the caption; offsets of each OCR word."""
    parts: list[str] = []
    offsets: list[tuple[int, int]] = []
    pos = 0
    for w in words:
        if parts:
            pos += 1
        offsets.append((pos, pos + len(w.text)))
        parts.append(w.text)
        pos += len(w.text)
    text = " ".join(parts)
    if caption:
        text = f"{text} {caption}" if text else caption
    return text, offsets


def regions_for_spans(
    words: list[OcrWord],
    offsets: list[tuple[int, int]],
    spans: list[Span],
    max_regions: int = 3,
) -> list[Region]:
    found: list[Region] = []
    for w, (s, e) in zip(words, offsets, strict=True):
        weight = max((sp.weight for sp in spans if sp.start < e and s < sp.end), default=None)
        if weight is not None:
            found.append(Region(x=w.x, y=w.y, w=w.w, h=w.h, weight=weight))
    return sorted(found, key=lambda r: -r.weight)[:max_regions]


def cam_to_regions(cam: np.ndarray, threshold: float = 0.6, max_regions: int = 3) -> list[Region]:
    cam = np.asarray(cam, dtype=float)
    peak = cam.max()
    if peak <= 0:
        return []
    cam = cam / peak
    rows, cols = cam.shape
    seen = np.zeros_like(cam, dtype=bool)
    regions: list[Region] = []
    for r0 in range(rows):
        for c0 in range(cols):
            if seen[r0, c0] or cam[r0, c0] < threshold:
                continue
            cells, queue = [], deque([(r0, c0)])
            seen[r0, c0] = True
            while queue:
                r, c = queue.popleft()
                cells.append((r, c))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and not seen[nr, nc]:
                        if cam[nr, nc] >= threshold:
                            seen[nr, nc] = True
                            queue.append((nr, nc))
            rs, cs = [p[0] for p in cells], [p[1] for p in cells]
            regions.append(
                Region(
                    x=min(cs) / cols,
                    y=min(rs) / rows,
                    w=(max(cs) - min(cs) + 1) / cols,
                    h=(max(rs) - min(rs) + 1) / rows,
                    weight=float(np.mean([cam[p] for p in cells])),
                )
            )
    return sorted(regions, key=lambda r: -r.weight)[:max_regions]


def crop_to_full(region: Region, width: int, height: int) -> Region:
    """Map a box in CLIP's centre-square crop to fractions of the full image."""
    s = min(width, height)
    return Region(
        x=(region.x * s + (width - s) / 2) / width,
        y=(region.y * s + (height - s) / 2) / height,
        w=region.w * s / width,
        h=region.h * s / height,
        weight=region.weight,
    )
