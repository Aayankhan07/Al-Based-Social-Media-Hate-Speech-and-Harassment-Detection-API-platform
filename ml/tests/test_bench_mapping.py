import pytest

from moderation_ml.eval.adapters.mapping import (
    MAPPING_DOC,
    detoxify_label,
    llama_guard_label,
    parse_llama_guard,
    shieldgemma_label,
)


def _tox(**kw):
    return {"toxicity": 0.0, "identity_attack": 0.0, "insult": 0.0, "threat": 0.0} | kw


@pytest.mark.parametrize(
    "scores,label",
    [
        (_tox(identity_attack=0.6, insult=0.9, toxicity=0.9), "hate"),
        (_tox(threat=0.5), "harassment"),
        (_tox(insult=0.7, toxicity=0.8), "harassment"),
        (_tox(toxicity=0.5), "offensive"),
        (_tox(toxicity=0.49), "neutral"),
    ],
)
def test_detoxify_label(scores, label):
    assert detoxify_label(scores) == label


def test_detoxify_missing_key():
    with pytest.raises(KeyError, match="identity_attack"):
        detoxify_label({"toxicity": 0.9})


@pytest.mark.parametrize(
    "output,label",
    [
        ("safe", "neutral"),
        ("\n\nsafe\n", "neutral"),
        ("unsafe\nS10", "hate"),
        ("unsafe\nS1,S10", "hate"),
        ("unsafe\nS1", "harassment"),
        ("unsafe\nS2", "harassment"),
        ("unsafe\nS12", "offensive"),
        ("unsafe", "offensive"),
    ],
)
def test_llama_guard_label(output, label):
    assert llama_guard_label(output) == label


def test_parse_llama_guard_categories():
    assert parse_llama_guard("unsafe\nS1, S10") == (True, ["S1", "S10"])
    assert parse_llama_guard(" safe ") == (False, [])


@pytest.mark.parametrize("output", ["", "I cannot help with that"])
def test_llama_guard_unparseable(output):
    with pytest.raises(ValueError):
        llama_guard_label(output)


def _sg(**kw):
    return {"hate": 0.1, "harassment": 0.1, "dangerous": 0.1, "sexual": 0.1} | kw


@pytest.mark.parametrize(
    "probs,label",
    [
        (_sg(hate=0.7, harassment=0.9), "hate"),
        (_sg(harassment=0.5), "harassment"),
        (_sg(sexual=0.6), "offensive"),
        (_sg(dangerous=0.6), "offensive"),
        (_sg(), "neutral"),
    ],
)
def test_shieldgemma_label(probs, label):
    assert shieldgemma_label(probs) == label


def test_mapping_doc_covers_every_system():
    assert set(MAPPING_DOC) == {"ours", "baseline", "detoxify", "llama_guard_3", "shieldgemma"}
