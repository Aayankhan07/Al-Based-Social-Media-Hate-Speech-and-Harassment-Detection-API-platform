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


def _box(x):
    return [[x, 0], [x + 10, 0], [x + 10, 5], [x, 5]]


def test_pick_ocr_lines_uses_urdu_only_when_it_is_urdu_script_and_more_confident():
    from moderation_api.detectors.image_utils import pick_ocr_lines

    latin = [(_box(0), "DON'T START", 0.91), (_box(20), "pl1ak", 0.20), (_box(40), "i [ove", 0.19)]
    urdu = [
        (_box(20), "پاکستان", 0.85),
        # The Arabic-script model turns English into Arabic-letter junk at near-zero confidence.
        (_box(40), "ۂپ[ تش[٥ا", 0.0),
    ]
    assert pick_ocr_lines(latin, urdu) == [
        (_box(0), "DON'T START", 0.91),
        (_box(20), "پاکستان", 0.85),
        (_box(40), "i [ove", 0.19),
    ]


def test_pick_ocr_lines_keeps_latin_when_urdu_read_is_not_urdu_script():
    from moderation_api.detectors.image_utils import pick_ocr_lines

    assert pick_ocr_lines([(_box(0), "cupcake", 0.30)], [(_box(0), "CUPC4KE", 0.95)]) == [
        (_box(0), "cupcake", 0.30)
    ]


class _FakeReader:
    def __init__(self, reads):
        self.reads, self.detected, self.asked = reads, 0, []

    def detect(self, img, **kw):
        self.detected += 1
        self.detect_kw = kw
        return [[[0, 10, 0, 5], [20, 30, 0, 5]]], [[]]

    def recognize(self, img, horizontal_list, free_list):
        self.asked.append(horizontal_list)
        return [(_box(h[0]), *self.reads[h[0]]) for h in horizontal_list]


def test_two_script_ocr_detects_once_and_reads_urdu_only_where_latin_is_unsure():
    from moderation_api.detectors.image_utils import two_script_ocr

    latin = _FakeReader({0: ("CUPCAKE", 0.9), 20: ("x1", 0.1)})
    urdu = _FakeReader({0: ("never asked", 1.0), 20: ("اردو", 0.8)})
    ocr = two_script_ocr(latin, urdu)
    assert [t for _, t, _ in ocr(np.zeros((5, 40, 3)))] == ["CUPCAKE", "اردو"]
    assert (latin.detected, urdu.detected) == (1, 0)
    assert urdu.asked == [[[20, 30, 0, 5]]]


def test_two_script_ocr_skips_urdu_when_latin_is_confident_everywhere():
    from moderation_api.detectors.image_utils import two_script_ocr

    latin = _FakeReader({0: ("a", 0.9), 20: ("b", 0.8)})
    urdu = _FakeReader({})
    assert [t for _, t, _ in two_script_ocr(latin, urdu)(np.zeros((5, 40, 3)))] == ["a", "b"]
    assert urdu.asked == []
    assert [t for _, t, _ in two_script_ocr(latin, None)(np.zeros((5, 40, 3)))] == ["a", "b"]


def test_two_script_ocr_passes_the_detection_canvas_size():
    from moderation_api.detectors.image_utils import two_script_ocr

    latin = _FakeReader({0: ("a", 0.9), 20: ("b", 0.8)})
    two_script_ocr(latin, None, canvas_size=640)(np.zeros((5, 40, 3)))
    assert latin.detect_kw == {"canvas_size": 640}


def test_two_script_ocr_rereads_tilted_boxes_through_the_free_list():
    from moderation_api.detectors.image_utils import two_script_ocr

    # easyocr reports tilted text as a quadrilateral with float corners; slicing an image with
    # them as a horizontal box raises TypeError.
    tilted = [[1.5, 2.0], [30.2, 6.1], [29.8, 12.3], [1.1, 8.2]]

    class Latin:
        def detect(self, img, **kw):
            return [[[0, 10, 0, 5]]], [[tilted]]

        def recognize(self, img, horizontal_list, free_list):
            return [(_box(0), "x1", 0.1), (tilted, "l0l", 0.2)]

    class Urdu:
        def recognize(self, img, horizontal_list, free_list):
            self.asked = (horizontal_list, free_list)
            return [(_box(0), "اردو", 0.8), (tilted, "سلام", 0.9)]

    urdu = Urdu()
    read = two_script_ocr(Latin(), urdu)(np.zeros((20, 40, 3)))
    assert [t for _, t, _ in read] == ["اردو", "سلام"]
    assert urdu.asked == ([[0, 10, 0, 5]], [tilted])


def test_drop_unsure_removes_low_confidence_words_only():
    from moderation_api.detectors.image_utils import OcrWord, drop_unsure

    words = [OcrWord("racist", 0, 0, 0.1, 0.1, 0.9), OcrWord("'n1", 0, 0, 0.1, 0.1, 0.05)]
    assert [w.text for w in drop_unsure(words, 0.2)] == ["racist"]
    assert drop_unsure(words, 0.0) == words


def test_upscaled_size_enlarges_small_images_and_never_shrinks():
    from moderation_api.detectors.image_utils import ocr_size

    assert ocr_size((300, 150), max_side=1024, min_side=600) == (600, 300)
    assert ocr_size((800, 400), max_side=1024, min_side=600) == (800, 400)
    assert ocr_size((2048, 1024), max_side=1024, min_side=600) == (1024, 512)
    assert ocr_size((300, 150), max_side=1024, min_side=0) == (300, 150)
    assert ocr_size((5000, 1), max_side=1024, min_side=0) == (1024, 1)


def test_text_share_depends_on_language():
    from moderation_api.detectors.image_utils import text_share

    cfg = {"alpha": 0.0, "alpha_by_language": {"ur": 0.7, "ur-Latn": 0.6}}
    assert [text_share(cfg, x) for x in ("en", "ur", "ur-Latn", None)] == [0.0, 0.7, 0.6, 0.0]
    assert text_share({"alpha": 0.5}, "ur") == 0.5
