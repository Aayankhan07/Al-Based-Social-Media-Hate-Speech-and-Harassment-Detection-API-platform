"""Reuse of reviewers' decisions on images (spec 09, Known images).

The same file gets the reviewed decision without running the model. A look-alike (resized or
re-compressed copy) of a harmful image is only sent to a person: the same picture with other words
often has the opposite meaning, and a picture hash cannot tell the two apart."""

import io
import warnings

import numpy as np
from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from moderation_api.db.models import ImageMatch, RequestRecord
from moderation_api.detectors.base import LABELS, DetectorOutput, Explanation
from moderation_api.ids import new_id

VERSION = "image-match-v1"
SIDE = 16  # 256-bit difference hash
# On 900 resized/re-compressed memes 93% stay within this distance.
MAX_DISTANCE = 7
MAX_PIXELS = 40_000_000
MAX_CANDIDATES = 5000


def fingerprint(data: bytes) -> str | None:
    """Difference hash as 64 hex digits; None when the image cannot be read here (an API without
    Pillow still matches identical files)."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data))
            if img.width * img.height > MAX_PIXELS:
                return None
            small = img.convert("L").resize((SIDE + 1, SIDE), Image.Resampling.LANCZOS)
    except Exception:  # corrupt input: the detector reports it
        return None
    a = np.asarray(small, dtype=np.int16)
    return np.packbits(a[:, 1:] > a[:, :-1]).tobytes().hex()


def distance(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def lookup(db: Session, sha256: str, phash: str | None) -> tuple[ImageMatch | None, bool]:
    """(decision on this very file, whether it looks like an image reviewed as harmful)."""
    cond = ImageMatch.sha256 == sha256
    if phash:
        cond = or_(cond, ImageMatch.label != "neutral")
    # DECISION: a plain scan; a few thousand reviewed images need no similarity index.
    rows = db.scalars(
        select(ImageMatch)
        .where(cond)
        .order_by((ImageMatch.sha256 == sha256).desc(), ImageMatch.created_at.desc())
        .limit(MAX_CANDIDATES)
    ).all()
    if rows and rows[0].sha256 == sha256:
        return rows[0], False
    near = phash is not None and any(
        r.phash and distance(r.phash, phash) <= MAX_DISTANCE for r in rows
    )
    return None, near


def known_output(match: ImageMatch) -> DetectorOutput:
    return DetectorOutput(
        label=match.label,
        scores={k: 1.0 if k == match.label else 0.0 for k in LABELS},
        target_groups=match.target_groups,
        explanation=Explanation(method="known_image", normalized_text=""),
        model_version=VERSION,
        extra={"ocr_text": "", "text_label": match.label},
    )


def remember(db: Session, req: RequestRecord, label: str, target_groups: list[str]) -> None:
    """Stores a reviewer's decision. `image_phash` is None for text, threads and captioned images
    (a caption can change the meaning of the same picture). The caller commits."""
    if req.endpoint != "image" or req.image_phash is None:
        return
    db.execute(delete(ImageMatch).where(ImageMatch.sha256 == req.input_hash))
    db.add(
        ImageMatch(
            id=new_id("img"),
            sha256=req.input_hash,
            phash=req.image_phash or None,
            label=label,
            target_groups=target_groups,
            request_id=req.id,
        )
    )


def forget(db: Session, request_id: str) -> None:
    db.execute(delete(ImageMatch).where(ImageMatch.request_id == request_id))
