import numpy as np
import pytest

from moderation_api.detectors.base import Span
from moderation_api.detectors.image_utils import (
    OcrWord,
    cam_to_regions,
    crop_to_full,
    fuse_scores,
    join_text,
    regions_for_spans,
    sniff_image_type,
)


@pytest.mark.parametrize(
    "head,kind",
    [
        (b"\x89PNG\r\n\x1a\n" + b"0" * 8, "png"),
        (b"\xff\xd8\xff\xe0" + b"0" * 8, "jpeg"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "webp"),
        (b"GIF89a" + b"0" * 8, None),
        (b"", None),
    ],
)
def test_sniff(head, kind):
    assert sniff_image_type(head) == kind


def test_fuse_scores():
    head = {"hate": 0.2, "offensive": 0.2, "harassment": 0.2, "neutral": 0.4}
    text = {"hate": 0.6, "offensive": 0.0, "harassment": 0.0, "neutral": 0.4}
    out = fuse_scores(text, head, 0.5)
    assert out["hate"] == pytest.approx(0.4)
    assert sum(out.values()) == pytest.approx(1.0)
    assert fuse_scores(None, head, 0.5) == pytest.approx(head)


def test_join_text_and_span_regions():
    words = [OcrWord("you", 0.1, 0.1, 0.1, 0.05, 0.9), OcrWord("idiot", 0.3, 0.1, 0.2, 0.05, 0.9)]
    text, offsets = join_text(words, "look")
    assert text == "you idiot look"
    assert offsets == [(0, 3), (4, 9)]
    assert join_text([], "only caption") == ("only caption", [])
    regions = regions_for_spans(words, offsets, [Span(start=4, end=9, text="idiot", weight=0.8)])
    assert [(r.x, r.w, r.weight) for r in regions] == [(0.3, 0.2, 0.8)]


def test_cam_to_regions():
    cam = np.zeros((7, 7))
    cam[0:2, 0:2] = 1.0  # top-left blob
    cam[5, 5] = 0.7  # small blob bottom-right
    regions = cam_to_regions(cam, threshold=0.6)
    assert len(regions) == 2
    top = regions[0]
    assert (top.x, top.y) == (0.0, 0.0)
    assert top.w == pytest.approx(2 / 7) and top.h == pytest.approx(2 / 7)
    assert top.weight == pytest.approx(1.0)
    assert cam_to_regions(np.zeros((7, 7))) == []


def test_crop_to_full_wide_image():
    from moderation_api.detectors.base import Region

    # 200x100 image: centre crop is 100x100 starting at x=50.
    r = crop_to_full(Region(x=0.0, y=0.5, w=0.5, h=0.25, weight=0.7), 200, 100)
    assert (r.x, r.y, r.w, r.h, r.weight) == (0.25, 0.5, 0.25, 0.25, 0.7)
    full = crop_to_full(Region(x=0.0, y=0.0, w=1.0, h=1.0, weight=1.0), 200, 100)
    assert (full.x, full.w, full.y, full.h) == (0.25, 0.5, 0.0, 1.0)


def test_crop_to_full_tall_image():
    from moderation_api.detectors.base import Region

    r = crop_to_full(Region(x=0.5, y=0.0, w=0.5, h=0.5, weight=1.0), 100, 200)
    assert (r.x, r.y, r.w, r.h) == (0.5, 0.25, 0.5, 0.25)
