from moderation_ml.data.synth_threads import Session, SessionMessage
from moderation_ml.eval.evaluate_thread import (
    SessionPrediction,
    build_detector,
    compute_thread_metrics,
    failure_reason,
    latency_threads,
    measure_latency,
    predict_session,
)


def _msg(i, author, label="neutral", reply_to=None):
    text = "you stubharass" if label != "neutral" else "hello there"
    return SessionMessage(
        id=f"m{i}", author_id=author, text=text, reply_to=reply_to, source_label=label
    )


def _session(sid, pattern, label, msgs, offenders=(), target=None, structure="reply"):
    return Session(
        id=sid,
        dataset="synthetic",
        language="en",
        pattern=pattern,
        structure=structure,
        label=label,
        target=target,
        offenders=list(offenders),
        messages=msgs,
    )


REPEATED = _session(
    "s1",
    "repeated_targeting",
    1,
    [_msg(1, "u1")] + [_msg(i, "u2", "harassment", "m1") for i in (2, 3, 4)],
    ["u2"],
    "u1",
)
PILE = _session(
    "s2",
    "pile_on",
    1,
    [_msg(1, "u1")] + [_msg(i, f"u{i}", "harassment") for i in (2, 3, 4)],
    ["u2", "u3", "u4"],
    "u1",
    structure="order",
)
NONE = _session("s3", "none", 0, [_msg(1, "u1"), _msg(2, "u2", reply_to="m1")])
SINGLE = _session(
    "s4", "single_incident", 0, [_msg(1, "u1"), _msg(2, "u3", "harassment", "m1")], ["u3"], "u1"
)


def test_predict_session_with_stub_text_detector():
    det = build_detector("stub")
    p = predict_session(det, REPEATED)
    assert p.pattern == "repeated_targeting"
    assert p.offenders[0] == "u2" and p.targets[0] == "u1"
    assert p.score >= 0.5
    assert p.flagged_ids == ["m2", "m3", "m4"]
    # order structure: each attacker's target is the previous author, so the pile-on splits
    assert predict_session(det, PILE).pattern == "single_incident"


def test_metrics_and_failure_reasons():
    preds = [
        SessionPrediction(
            id="s1",
            score=0.99,
            pattern="repeated_targeting",
            offenders=["u2"],
            targets=["u1"],
            flagged_ids=["m2", "m3", "m4"],
        ),
        SessionPrediction(
            id="s2", score=0.2, pattern="none", offenders=[], targets=[], flagged_ids=[]
        ),
        SessionPrediction(
            id="s3", score=0.01, pattern="none", offenders=[], targets=[], flagged_ids=[]
        ),
        SessionPrediction(
            id="s4",
            score=0.63,
            pattern="single_incident",
            offenders=["u3"],
            targets=["u1"],
            flagged_ids=["m2"],
        ),
    ]
    m = compute_thread_metrics([REPEATED, PILE, NONE, SINGLE], preds)
    assert m["overall"] == {"n": 4, "positives": 2, "precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert m["offender_precision_at_1"] == 1.0
    assert m["offender_coverage"] == 0.5
    assert m["target_accuracy"] == 1.0
    assert m["pattern_confusion"]["pile_on"] == {"none": 1}
    assert m["per_pattern"]["single_incident"] == {"n": 1, "flagged_rate": 1.0}
    assert m["per_structure"]["order"]["n"] == 1
    assert m["failures"] == {"text_model_missed_attacks": 1, "single_strong_message": 1}


def test_failure_reason_target_and_pattern():
    misrouted = SessionPrediction(
        id="s2",
        score=0.3,
        pattern="single_incident",
        offenders=["u2"],
        targets=["u2"],
        flagged_ids=["m2", "m3", "m4"],
    )
    assert failure_reason(PILE, misrouted) == "target_misresolved"
    weak = SessionPrediction(
        id="s1",
        score=0.2,
        pattern="none",
        offenders=["u2"],
        targets=["u1"],
        flagged_ids=["m2", "m3", "m4"],
    )
    assert failure_reason(REPEATED, weak) == "pattern_rule_not_met"
    noisy = SessionPrediction(
        id="s3",
        score=0.6,
        pattern="single_incident",
        offenders=["u2"],
        targets=["u1"],
        flagged_ids=["m2"],
    )
    assert failure_reason(NONE, noisy) == "neutral_messages_flagged"
    assert failure_reason(REPEATED, weak.model_copy(update={"score": 0.9})) is None


def test_latency_threads_and_measure():
    threads = latency_threads([REPEATED, PILE, NONE, SINGLE], size=3, n=2)
    assert [len(t) for t in threads] == [3, 3]
    assert [m.id for m in threads[0]] == ["t0", "t1", "t2"]
    lat = measure_latency(build_detector("stub"), threads)
    assert lat["n"] == 2 and lat["p95"] >= lat["p50"] >= 0
