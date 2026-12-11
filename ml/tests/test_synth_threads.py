import random
from collections import Counter

import pytest

from moderation_ml.data.synth_threads import (
    PATTERNS,
    build_pools,
    read_sessions,
    synth_session,
    synth_sessions,
    write_session_manifest,
    write_sessions,
)
from moderation_ml.schema import Record


def _rec(i, label, text, split="test", language="en", uncertain=False):
    return Record(
        id=f"r{i}",
        dataset="d",
        text=text,
        language=language,
        label=label,
        split=split,
        uncertain=uncertain,
    )


RECS = [
    _rec(1, "neutral", "hello there"),
    _rec(2, "neutral", "nice game"),
    _rec(3, "harassment", "you stubharass"),
    _rec(4, "hate", "stubhate them"),
    _rec(5, "offensive", "stuboffend lol"),
    _rec(6, "neutral", "train only", split="train"),
    _rec(7, "neutral", "x" * 300),
    _rec(8, "neutral", "unsure", uncertain=True),
    _rec(9, "neutral", "urdu text", language="ur"),
]
POOLS = build_pools(RECS, language="en")


def _attacks(s):
    return [m for m in s.messages if m.source_label != "neutral"]


def test_build_pools_filters_split_length_uncertain_language():
    assert sorted(t for t, _ in POOLS.neutral) == ["hello there", "nice game"]
    assert sorted(lbl for _, lbl in POOLS.abusive) == ["harassment", "hate"]
    assert POOLS.mild == [("stuboffend lol", "offensive")]
    with pytest.raises(ValueError, match="abusive"):
        build_pools(RECS, language="ur")


def test_repeated_targeting_reply():
    s = synth_session(random.Random(1), POOLS, "repeated_targeting", "reply", "s1", 12, "en")
    att = _attacks(s)
    assert s.label == 1 and len(s.offenders) == 1
    assert s.target == s.messages[0].author_id
    assert len(att) >= 3 and {m.author_id for m in att} == set(s.offenders)
    by_id = {m.id: m for m in s.messages}
    assert all(by_id[m.reply_to].author_id == s.target for m in att)
    stamps = [m.timestamp for m in s.messages]
    assert stamps == sorted(stamps)
    assert len({t[:16] for t in stamps}) == len(stamps)  # every message in its own minute


def test_pile_on_mention():
    s = synth_session(random.Random(2), POOLS, "pile_on", "mention", "s2", 10, "en")
    att = _attacks(s)
    assert s.label == 1 and len(s.offenders) >= 3
    assert sorted(m.author_id for m in att) == sorted(s.offenders)
    assert all(m.text.startswith(f"@{s.target} ") for m in att)
    assert all(m.reply_to is None for m in s.messages)


def test_none_and_single_incident_order():
    n = synth_session(random.Random(3), POOLS, "none", "order", "s3", 8, "en")
    assert n.label == 0 and n.offenders == [] and n.target is None and not _attacks(n)
    one = synth_session(random.Random(4), POOLS, "single_incident", "order", "s4", 8, "en")
    assert one.label == 0 and len(_attacks(one)) == 1
    assert _attacks(one)[0].source_label in ("hate", "harassment")
    assert all(m.reply_to is None for m in one.messages)


def test_synth_sessions_balanced_deterministic_roundtrip(tmp_path):
    a = synth_sessions(POOLS, 24, seed=7, language="en")
    assert a == synth_sessions(POOLS, 24, seed=7, language="en")
    assert Counter(s.pattern for s in a) == {p: 6 for p in PATTERNS}
    assert Counter(s.structure for s in a) == {"reply": 8, "mention": 8, "order": 8}
    assert all(6 <= len(s.messages) <= 30 for s in a)
    assert len({s.id for s in a}) == 24
    write_sessions(tmp_path / "s.jsonl", a)
    assert read_sessions(tmp_path / "s.jsonl") == a
    h = write_session_manifest(tmp_path / "m.sha256", a)
    a[0].label = 1 - a[0].label
    assert write_session_manifest(tmp_path / "m2.sha256", a) != h
