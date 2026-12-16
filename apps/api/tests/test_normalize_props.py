"""Property tests: every normalisation step keeps spans mappable to the original text."""

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from moderation_api.normalize import STEPS, normalize_with_map

# Characters each step acts on, plus whole words that trigger the multi-character rules.
PIECES = [
    *"abcdeiostkAIO 01345 7@$!*#.\n\t",
    "​", "‍", "﻿", "\x00", "\x0b", "\x0c", "\x85", "\x1f","́", "ﬁ", "Ａ",
    "а", "о", "\U0001f170", "⭕", "️",
    "ک", "ك", "ی", "ي", "ہ", "ه", "َ", "ـ",
    "ﺏ", "ﮎ",
    "kaafir", "ch*tiya", "Kafiiir", "b3w4koof", "sooooo", "https://x.co/a", "www.y.pk",
    "@user", "#tag",
]  # fmt: skip
texts = st.lists(st.sampled_from(PIECES), max_size=40).map("".join)
STEP_SETS = [None, *[(name,) for name in STEPS]]


# Joining "i d i o t" is the one step that works across words.
LOCAL = [name for name in STEPS if name != "spelled_out"]


def _check(original: str, steps) -> None:
    text, m = normalize_with_map(original, steps)
    assert len(m) == len(text)
    for i in range(len(text)):
        assert 0 <= m.starts[i] < m.ends[i] <= len(original)
        if i:
            assert m.starts[i - 1] <= m.starts[i] and m.ends[i - 1] <= m.ends[i]
    if steps is None or "spelled_out" in steps:
        return
    for i in range(len(text)):
        # No normalised character draws on two different words of the original.
        assert not re.search(r"\S\s+\S", original[m.starts[i] : m.ends[i]])
    for tok in re.finditer(r"\S+", original):
        s, e = tok.span()
        inside = "".join(text[i] for i in range(len(text)) if s <= m.starts[i] and m.ends[i] <= e)
        # Token locality: what a word becomes does not depend on its neighbours, so a span over
        # normalised text maps back to exactly the original words that produced it.
        assert inside == normalize_with_map(original[s:e], steps)[0]


@pytest.mark.parametrize(
    "steps",
    [*STEP_SETS, LOCAL],
    ids=lambda s: "all" if s is None else s[0] if len(s) == 1 else "local",
)
@settings(max_examples=300, deadline=None)
@given(original=texts)
def test_offsets_map_back_after_every_step(steps, original):
    _check(original, steps)


@settings(max_examples=300, deadline=None)
@given(original=texts, data=st.data())
def test_to_original_is_monotonic_and_in_bounds(original, data):
    text, m = normalize_with_map(original)
    a = data.draw(st.integers(0, len(text)))
    b = data.draw(st.integers(a, len(text)))
    s, e = m.to_original(a, b)
    assert 0 <= s <= e <= len(original)
    assert (s < e) == (a < b)
