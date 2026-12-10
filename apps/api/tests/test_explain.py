import numpy as np

from moderation_api.detectors.explain import occlusion_spans

LABELS = ["hate", "offensive", "harassment", "neutral"]


def fake_run(texts):
    # hate prob = 0.9 if the word "bad" is present else 0.1
    probs = np.array([[0.9, 0.0, 0.0, 0.1] if "bad" in t else [0.1, 0.0, 0.0, 0.9] for t in texts])
    return probs, np.zeros((len(texts), 9))


def test_occlusion_finds_trigger_word():
    text = "you are bad people"
    spans = occlusion_spans(text, "hate", LABELS, fake_run)
    assert spans[0].text == "bad" and spans[0].weight == 1.0
    assert text[spans[0].start : spans[0].end] == "bad"
    assert all(s.weight <= 1.0 for s in spans)


def test_occlusion_empty_when_no_drop():
    # masking one "bad" still leaves the other
    assert occlusion_spans("bad bad", "hate", LABELS, fake_run) == []


def test_occlusion_empty_text():
    assert occlusion_spans("   ", "hate", LABELS, fake_run) == []


def test_map_spans_back_to_original_text():
    from moderation_api.detectors.explain import map_spans
    from moderation_api.normalize import normalize_with_map

    original = "you are b\u200bad people"
    text, omap = normalize_with_map(original)
    assert text == "you are bad people"
    spans = map_spans(occlusion_spans(text, "hate", LABELS, fake_run), omap, original)
    assert spans[0].text == "b\u200bad"
    assert original[spans[0].start : spans[0].end] == spans[0].text
