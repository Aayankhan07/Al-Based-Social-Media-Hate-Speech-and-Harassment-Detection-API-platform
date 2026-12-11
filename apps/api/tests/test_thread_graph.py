import pytest

from moderation_api.detectors.base import DetectorOutput, Explanation, ThreadMessage
from moderation_api.detectors.thread_graph import (
    analyse_thread,
    message_weight,
    noisy_or,
    resolve_targets,
)


def _out(label: str = "neutral", p: float = 0.97) -> DetectorOutput:
    if label == "neutral":
        scores = {"hate": 0.01, "offensive": 0.01, "harassment": 0.01, "neutral": 0.97}
    else:
        scores = {"hate": 0.0, "offensive": 0.0, "harassment": 0.0, "neutral": round(1 - p, 6)}
        scores[label] = p
    return DetectorOutput(
        label=label, scores=scores, explanation=Explanation(method="none"), model_version="t"
    )


def _m(i, author, text="hi", reply_to=None, minute=None) -> ThreadMessage:
    ts = None if minute is None else f"2026-12-05T09:{minute:02d}:00Z"
    return ThreadMessage(id=f"m{i}", author_id=author, text=text, reply_to=reply_to, timestamp=ts)


def test_message_weight_and_noisy_or():
    assert message_weight({"hate": 0.6, "offensive": 0.9, "harassment": 0.2, "neutral": 0}) == 0.6
    assert message_weight({"hate": 0.1, "offensive": 0.9, "harassment": 0.2, "neutral": 0}) == 0.45
    assert noisy_or([0.5, 0.5]) == pytest.approx(0.75)
    assert noisy_or([]) == 0.0


def test_resolve_targets_reply_mention_display_name_order_and_self():
    msgs = [
        _m(1, "u1"),
        _m(2, "u2", reply_to="m1"),
        _m(3, "u3", text="@U2 look"),
        _m(4, "u3", text="@ali see this"),
        _m(5, "u3", text="again"),
        _m(6, "u1", reply_to="m1"),
    ]
    assert resolve_targets(msgs, {"Ali": "u1"}) == {
        "m1": None,  # first message, nobody before it
        "m2": "u1",  # reply
        "m3": "u2",  # @mention of an author id, case-insensitive
        "m4": "u1",  # @mention of a display name
        "m5": "u2",  # previous message by a different author
        "m6": None,  # reply to own message: no self-edge
    }


def test_repeated_targeting():
    msgs = [_m(1, "u1")]
    msgs += [_m(i, "u2", reply_to="m1", minute=i) for i in (2, 3, 4)]
    msgs += [_m(5, "u3", reply_to="m1")]
    outs = [_out()] + [_out("harassment", 0.8)] * 3 + [_out()]
    r = analyse_thread(msgs, outs)
    assert r.pattern == "repeated_targeting"
    assert r.harassment_score == pytest.approx(0.992)
    assert [(a.author_id, a.message_ids) for a in r.offenders] == [("u2", ["m2", "m3", "m4"])]
    assert r.offenders[0].score == pytest.approx(0.992)
    assert [a.author_id for a in r.targets] == ["u1"]
    edge = next(e for e in r.edges if e.source == "u2")
    assert (edge.target, edge.count, edge.weight) == ("u1", 3, pytest.approx(2.4))


def test_repeated_within_one_minute_is_not_a_pattern():
    msgs = [_m(1, "u1")] + [_m(i, "u2", reply_to="m1", minute=1) for i in (2, 3, 4)]
    outs = [_out()] + [_out("harassment", 0.8)] * 3
    r = analyse_thread(msgs, outs)
    assert r.pattern == "single_incident"
    assert r.harassment_score == pytest.approx(0.992 * 0.7, abs=1e-4)


def test_repeated_without_timestamps_counts():
    msgs = [_m(1, "u1")] + [_m(i, "u2", reply_to="m1") for i in (2, 3, 4)]
    r = analyse_thread(msgs, [_out()] + [_out("harassment", 0.8)] * 3)
    assert r.pattern == "repeated_targeting"


def test_mild_repeated_messages_below_mean_severity():
    msgs = [_m(1, "u1")] + [_m(i, "u2", reply_to="m1") for i in (2, 3, 4)]
    r = analyse_thread(msgs, [_out()] + [_out("offensive", 0.8)] * 3)  # weight 0.4 each
    assert r.pattern == "none"
    assert r.harassment_score == pytest.approx((1 - 0.6**3) * 0.3, abs=1e-4)
    assert [a.author_id for a in r.offenders] == ["u2"]  # non-neutral, still attributed


def test_pile_on():
    msgs = [_m(1, "u1")] + [_m(i, f"u{i}", reply_to="m1") for i in (2, 3, 4)]
    r = analyse_thread(msgs, [_out()] + [_out("harassment", 0.7)] * 3)
    assert r.pattern == "pile_on"
    assert r.harassment_score == pytest.approx(0.7)
    assert [(a.author_id, a.message_ids) for a in r.targets] == [("u1", ["m2", "m3", "m4"])]
    assert r.targets[0].score == pytest.approx(1 - 0.3**3, abs=1e-4)
    assert [a.author_id for a in r.offenders] == ["u2", "u3", "u4"]


def test_single_incident_and_none():
    r = analyse_thread([_m(1, "u1"), _m(2, "u2", reply_to="m1")], [_out(), _out("hate", 0.9)])
    assert (r.pattern, r.harassment_score) == ("single_incident", pytest.approx(0.63))
    r = analyse_thread([_m(1, "u1"), _m(2, "u2", reply_to="m1")], [_out(), _out()])
    assert r.pattern == "none"
    assert r.harassment_score == pytest.approx(0.003)
    assert r.offenders == [] and r.targets == []
    assert [(e.source, e.target, e.count) for e in r.edges] == [("u2", "u1", 0)]


def test_one_output_per_message():
    with pytest.raises(ValueError):
        analyse_thread([_m(1, "u1"), _m(2, "u2")], [_out()])
