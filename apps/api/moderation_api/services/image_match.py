"""Reuse of reviewers' decisions on harmful images (spec 09, Known images).

The same file gets the reviewed decision without running the model. A look-alike (resized or
re-compressed copy) is only sent to a person: the same picture with other words often has the
opposite meaning, and a picture hash cannot tell the two apart."""

import io
import threading
import warnings

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from moderation_api.db.models import ImageMatch, RequestRecord
from moderation_api.detectors.base import LABELS, DetectorOutput, Explanation
from moderation_api.ids import new_id

VERSION = "image-match-v1"
SIDE = 16  # 256-bit difference hash
# On 900 resized/re-compressed memes 93% stay within this distance.
MAX_DISTANCE = 7
# Below this share of neighbouring cells with a visible difference, a picture is too plain (one
# colour, a little text on white) for its hash to mean anything. All 1,500 memes checked are above.
MIN_DETAIL = 0.5
# Hashing runs in the request threads, so its memory is bounded: few at a time, none very large.
MAX_PIXELS = 16_000_000
MAX_CANDIDATES = 2000
_SLOTS = threading.BoundedSemaphore(2)


def fingerprint(data: bytes) -> str | None:
    """Difference hash as 64 hex digits. None when the image cannot be read here (an API without
    Pillow still matches identical files), is very large, or is too plain to compare."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with _SLOTS, warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data))
            if img.width * img.height > MAX_PIXELS:
                return None
            small = img.convert("L").resize((SIDE + 1, SIDE), Image.Resampling.LANCZOS)
    except Exception:  # corrupt input: the detector reports it
        return None
    a = np.asarray(small, dtype=np.int16)
    diff = a[:, 1:] - a[:, :-1]
    if (np.abs(diff) >= 2).mean() < MIN_DETAIL:
        return None
    return np.packbits(diff > 0).tobytes().hex()


def distance(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def lookup(db: Session, sha256: str, phash: str | None) -> tuple[ImageMatch | None, bool]:
    """(decision on this very file, whether it looks like an image reviewed as harmful)."""
    known = db.scalar(select(ImageMatch).where(ImageMatch.sha256 == sha256))
    if known is not None or phash is None:
        return known, False
    # DECISION: a plain scan of the newest hashes; a few thousand reviewed images need no
    # similarity index.
    hashes = db.scalars(
        select(ImageMatch.phash)
        .where(ImageMatch.phash.is_not(None))
        .order_by(ImageMatch.created_at.desc())
        .limit(MAX_CANDIDATES)
    )
    return None, any(distance(h, phash) <= MAX_DISTANCE for h in hashes)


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
    """Stores a reviewer's harmful verdict; the caller commits.

    Not stored: text, threads and captioned images (`image_phash` is None: a caption can change
    what a picture means); threats, so that they are escalated every time; and images whose words
    the reviewer could not see. A different verdict on the same file removes the stored one."""
    if req.endpoint != "image" or req.image_phash is None:
        return
    stored = db.scalar(select(ImageMatch).where(ImageMatch.sha256 == req.input_hash))
    if stored is not None:
        if stored.label != label:
            db.delete(stored)
        return
    # DECISION: "neutral" is never reused. The review page shows the words, not the picture, so a
    # reviewer cannot clear a picture for every customer.
    if label == "neutral" or req.policy_category == "threat" or not (req.input_text or "").strip():
        return
    try:
        with db.begin_nested():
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
    except IntegrityError:
        pass  # another reviewer stored the same file at this moment


def forget_file(db: Session, sha256: str) -> None:
    db.execute(delete(ImageMatch).where(ImageMatch.sha256 == sha256))


def forget_request(db: Session, request_id: str) -> None:
    db.execute(delete(ImageMatch).where(ImageMatch.request_id == request_id))
