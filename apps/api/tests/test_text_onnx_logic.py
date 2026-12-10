"""OnnxTextDetector logic with a fake model: no ONNX artifact needed."""

import numpy as np

from moderation_api.detectors.base import DetectorInput
from moderation_api.detectors.text_onnx import OnnxTextDetector
from moderation_api.normalize import normalize

LABELS = ["hate", "offensive", "harassment", "neutral"]
TARGETS = [
    "religion",
    "ethnicity",
    "nationality",
    "gender",
    "sexual_orientation",
    "disability",
    "caste",
    "political",
    "other",
]


def _detector(label: str) -> OnnxTextDetector:
    """Says `label` (0.9) when the text contains "kafir", else neutral; every target 0.9."""

    def run(texts):
        rows = [
            [0.9 if lbl == label else 0.1 / 3 for lbl in LABELS]
            if "kafir" in t
            else [0.01, 0.01, 0.01, 0.97]
            for t in texts
        ]
        return np.array(rows), np.full((len(texts), len(TARGETS)), 0.9)

    d = OnnxTextDetector("unused")
    d.labels, d.targets, d.version = LABELS, TARGETS, "text-fake-0"
    d._run = run
    return d


def _inp(text: str) -> DetectorInput:
    # As the router builds it: the original text plus its normalised form.
    return DetectorInput(text=text, normalized_text=normalize(text), language="ur-Latn")


def test_spans_refer_to_original_text():
    original = "tum ka\u200bfir ho"
    out = _detector("hate").predict(_inp(original))
    span = out.explanation.spans[0]
    assert (span.start, span.end, span.text) == (4, 10, "ka\u200bfir")
    assert out.explanation.normalized_text == "tum kafir ho"


def test_targets_only_for_hate():
    assert _detector("hate").predict(_inp("woh kafir hai")).target_groups == TARGETS
    out = _detector("harassment").predict(_inp("woh kafir hai"))
    assert out.label == "harassment" and out.target_groups == []
    assert _detector("offensive").predict(_inp("woh kafir hai")).target_groups == []
    assert _detector("neutral").predict(_inp("woh acha hai")).target_groups == []
