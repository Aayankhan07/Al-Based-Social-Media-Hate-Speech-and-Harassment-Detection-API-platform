from moderation_ml.eval.challenge import Example, challenge_metrics, load_examples


def test_examples_are_complete():
    rows = load_examples()
    assert len(rows) == len({r.text for r in rows}) >= 170
    assert {r.language for r in rows} == {"en", "ur", "ur-Latn"}
    assert {r.expected for r in rows} == {"safe", "harmful"}
    for lang in ("en", "ur", "ur-Latn"):
        assert {"insult", "hate", "threat", "everyday"} <= {
            r.category for r in rows if r.language == lang
        }


def test_metrics_count_each_side():
    rows = [
        Example("en", "insult", "harmful", "a"),
        Example("en", "insult", "harmful", "b"),
        Example("ur", "everyday", "safe", "c"),
        Example("ur", "everyday", "safe", "d"),
    ]
    m = challenge_metrics(rows, lambda e: e.text in "ac")
    assert (m["harmful_caught"], m["harmful"]) == (1, 2)
    assert (m["safe_passed"], m["safe"]) == (1, 2)
    assert m["by_group"]["en/insult"] == {"correct": 1, "n": 2}
    assert [(w["text"], w["expected"]) for w in m["wrong"]] == [("b", "harmful"), ("c", "safe")]
