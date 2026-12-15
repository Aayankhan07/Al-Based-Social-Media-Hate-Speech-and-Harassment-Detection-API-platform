import json
import sys

import pytest

from moderation_ml.eval.adapters import SYSTEMS, build_adapter
from moderation_ml.eval.adapters.base import CachedAdapter, CostModel, parse_cost
from moderation_ml.eval.adapters.detoxify_adapter import DetoxifyAdapter
from moderation_ml.eval.adapters.llama_guard import LlamaGuardAdapter
from moderation_ml.eval.adapters.mapping import SHIELDGEMMA_POLICIES
from moderation_ml.eval.adapters.ours import OursAdapter
from moderation_ml.eval.adapters.shieldgemma import ShieldGemmaAdapter, load_prompt_file
from moderation_ml.schema import LABELS


def test_parse_cost():
    assert parse_cost("hourly:0.36") == CostModel("hourly", 0.36)
    assert parse_cost("per_1k:1.5") == CostModel("per_1k", 1.5)
    assert parse_cost("unknown") == CostModel("unknown", None)
    with pytest.raises(ValueError, match="hourly"):
        parse_cost("monthly:3")


def test_cost_per_1k():
    # 1,000 requests of 360 ms = 360 s of machine time; 3.6 USD/h = 0.001 USD/s -> 0.36 USD
    assert CostModel("hourly", 3.6).per_1k(360.0) == pytest.approx(0.36)
    assert CostModel("per_1k", 2.0).per_1k(None) == 2.0
    assert CostModel("hourly", 3.6).per_1k(None) is None
    assert CostModel("unknown").per_1k(100.0) is None
    assert "USD/h" in CostModel("hourly", 3.6).describe()
    assert CostModel("unknown").describe() == "unknown"


class Counting:
    name = "fake"

    def __init__(self, version="v1"):
        self.version = version
        self.calls = []

    def predict_texts(self, texts):
        self.calls.append(list(texts))
        return ["hate" if "x" in t else "neutral" for t in texts]


class Erroring(Counting):
    """Counts an error for every text containing 'bad'."""

    def __init__(self):
        super().__init__()
        self.errors = 0

    def predict_texts(self, texts):
        self.calls.append(list(texts))
        self.errors += sum("bad" in t for t in texts)
        return ["neutral" for _ in texts]


def test_cache_resumes_and_stores_no_text(tmp_path):
    path = tmp_path / "fake.jsonl"
    inner = Counting()
    assert CachedAdapter(inner, path).predict_texts(["ax", "b", "ax"]) == [
        "hate",
        "neutral",
        "hate",
    ]
    assert inner.calls == [["ax", "b"]]
    inner2 = Counting()
    assert CachedAdapter(inner2, path).predict_texts(["b", "c"]) == ["neutral", "neutral"]
    assert inner2.calls == [["c"]]
    assert '"ax"' not in path.read_text(encoding="utf-8")


def test_cache_ignores_lines_of_another_version(tmp_path):
    path = tmp_path / "fake.jsonl"
    CachedAdapter(Counting("v1"), path).predict_texts(["ax"])
    inner = Counting("v2")
    assert CachedAdapter(inner, path).predict_texts(["ax"]) == ["hate"]
    assert inner.calls == [["ax"]]
    inner3 = Counting("v2")
    CachedAdapter(inner3, path).predict_texts(["ax"])
    assert inner3.calls == []


def test_cache_skips_truncated_last_line(tmp_path):
    path = tmp_path / "fake.jsonl"
    CachedAdapter(Counting(), path).predict_texts(["ax"])
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"k": "abc", "lab')
    inner = Counting()
    assert CachedAdapter(inner, path).predict_texts(["ax", "b"]) == ["hate", "neutral"]
    assert inner.calls == [["b"]]
    inner3 = Counting()
    assert CachedAdapter(inner3, path).predict_texts(["ax", "b"]) == ["hate", "neutral"]
    assert inner3.calls == []


def test_cache_keeps_error_count_across_resume(tmp_path):
    path = tmp_path / "fake.jsonl"
    first = CachedAdapter(Erroring(), path)
    first.predict_texts(["bad one", "fine"])
    assert first.errors == 1
    inner = Erroring()
    second = CachedAdapter(inner, path)
    second.predict_texts(["bad one", "fine"])
    assert inner.calls == [] and second.errors == 1


def test_ours_adapter_wraps_the_baseline(tmp_path):
    from moderation_ml.train.baseline_tfidf import TfidfPredictor

    texts = ["you are vile scum", "lovely weather today", "go away idiot", "nice cat picture"]
    labels = ["hate", "neutral", "harassment", "neutral"]
    TfidfPredictor().fit(texts * 2, labels * 2).save(tmp_path)
    a = OursAdapter("baseline", "tfidf", tmp_path)
    import hashlib

    digest = hashlib.sha256((tmp_path / "model.joblib").read_bytes()).hexdigest()[:8]
    assert a.name == "baseline" and a.hub_id is None
    assert a.version == f"text-tfidf-baseline-{digest}"
    out = a.predict_texts(["you are vile scum", "nice cat picture"])
    assert len(out) == 2 and all(lbl in LABELS for lbl in out)


def test_baseline_version_differs_for_different_artifacts(tmp_path):
    from moderation_ml.train.baseline_tfidf import TfidfPredictor

    base = ["you are vile scum", "lovely weather today", "go away idiot", "nice cat picture"]
    labels = ["hate", "neutral", "harassment", "neutral"]
    d1, d2 = tmp_path / "a", tmp_path / "b"
    TfidfPredictor().fit(base * 2, labels * 2).save(d1)
    TfidfPredictor().fit(base[::-1] * 3 + ["scum scum"], labels[::-1] * 3 + ["hate"]).save(d2)
    # Both artifacts carry the same version.txt, so only the model hash tells them apart.
    assert (d1 / "version.txt").read_text() == (d2 / "version.txt").read_text()
    assert (
        OursAdapter("baseline", "tfidf", d1).version != OursAdapter("baseline", "tfidf", d2).version
    )
    assert (
        OursAdapter("baseline", "tfidf", d1).version == OursAdapter("baseline", "tfidf", d1).version
    )


def test_ours_onnx_version_stays_the_version_file(tmp_path, monkeypatch):
    import moderation_ml.eval.adapters.ours as mod

    monkeypatch.setattr(mod, "load_predictor", lambda kind, art, mf: object())
    (tmp_path / "version.txt").write_text("text-xlmr-x\n")
    (tmp_path / "model.onnx").write_bytes(b"x")
    assert mod.OursAdapter("ours", "onnx", tmp_path).version == "text-xlmr-x"


def test_detoxify_adapter_batches():
    calls = []

    def scorer(texts):
        calls.append(len(texts))
        zero = [0.0] * len(texts)
        tox = [0.9 if "bad" in t else 0.1 for t in texts]
        return {"toxicity": tox, "identity_attack": zero, "insult": zero, "threat": zero}

    a = DetoxifyAdapter(scorer=scorer, batch_size=2)
    assert a.predict_texts(["bad", "ok", "bad words"]) == ["offensive", "neutral", "offensive"]
    assert calls == [2, 1]
    assert a.hub_id == "unitary/unbiased-toxic-roberta"


def test_llama_guard_adapter_counts_parse_errors():
    outs = {"a": "unsafe\nS10", "b": "safe", "c": "sorry?"}
    a = LlamaGuardAdapter(generate=lambda t: outs[t])
    assert a.predict_texts(["a", "b", "c"]) == ["hate", "neutral", "neutral"]
    assert a.errors == 1
    assert a.hub_id == "meta-llama/Llama-Guard-3-8B"


def test_llama_guard_parses_categories_on_the_verdict_line():
    from moderation_ml.eval.adapters.mapping import parse_llama_guard

    assert parse_llama_guard("unsafe S10") == (True, ["S10"])
    assert parse_llama_guard("unsafe\nS1,S10") == (True, ["S1", "S10"])
    assert parse_llama_guard("unsafe S1, S2") == (True, ["S1", "S2"])
    assert parse_llama_guard("safe") == (False, [])


def test_llama_guard_chat_template_asks_for_a_tensor_not_a_dict(monkeypatch):
    import sys
    import types

    seen = {}

    class Ids:
        shape = (1, 3)

        def to(self, device):
            return self

    class Tok:
        eos_token_id = 0

        def apply_chat_template(self, chat, **kw):
            seen.update(kw)
            return Ids()

        def decode(self, ids, skip_special_tokens=True):
            return "safe"

    class Model:
        device = "cpu"

        def generate(self, **kw):
            return [[0, 0, 0, 1]]

    torch = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    torch.no_grad = _NoGrad
    torch.float16 = "f16"
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda h: Tok())
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda h, **kw: Model())
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    assert LlamaGuardAdapter().predict_texts(["x"]) == ["neutral"]
    assert seen["return_tensors"] == "pt" and seen["return_dict"] is False


def _policies():
    return {p: f"POLICY-{p}" for p in SHIELDGEMMA_POLICIES}


def test_shieldgemma_prompt_and_label():
    seen = []

    def yes_prob(prompt):
        seen.append(prompt)
        return 0.9 if "POLICY-harassment" in prompt and "idiot" in prompt else 0.1

    a = ShieldGemmaAdapter("Q: {user_content}\nP: {policy}\nYes or No?", _policies(), yes_prob)
    assert a.predict_texts(["you idiot", "hello {policy}"]) == ["harassment", "neutral"]
    assert len(seen) == 8
    # the user's text is data, never a template
    assert "hello {policy}" in seen[-1]


def test_load_prompt_file(tmp_path):
    p = tmp_path / "sg.json"
    p.write_text(json.dumps({"template": "{user_content} {policy}", "policies": _policies()}))
    template, policies = load_prompt_file(p)
    assert template == "{user_content} {policy}" and policies["sexual"] == "POLICY-sexual"
    p.write_text(json.dumps({"template": "{user_content}", "policies": _policies()}))
    with pytest.raises(ValueError, match="policy"):
        load_prompt_file(p)
    p.write_text(json.dumps({"template": "{user_content} {policy}", "policies": {"hate": "x"}}))
    with pytest.raises(ValueError, match="harassment"):
        load_prompt_file(p)


def test_build_adapter_is_lazy(tmp_path):
    assert SYSTEMS == ("ours", "baseline", "detoxify", "llama_guard_3", "shieldgemma")
    a = build_adapter("detoxify")
    assert a.name == "detoxify" and "detoxify" not in sys.modules
    assert build_adapter("llama_guard_3", hub_id="org/other").hub_id == "org/other"
    with pytest.raises(ValueError, match="shieldgemma-prompt"):
        build_adapter("shieldgemma")
    with pytest.raises(ValueError, match="--artifact"):
        build_adapter("ours")
    with pytest.raises(ValueError, match="unknown system"):
        build_adapter("perspective")


def test_detoxify_version_resolved_at_init(monkeypatch):
    import moderation_ml.eval.adapters.detoxify_adapter as mod

    monkeypatch.setattr(mod, "package_version", lambda name: "0.5.2")
    assert mod.DetoxifyAdapter(scorer=lambda t: {}).version == "detoxify-0.5.2-unbiased"

    def missing(name):
        raise mod.PackageNotFoundError(name)

    monkeypatch.setattr(mod, "package_version", missing)
    assert mod.DetoxifyAdapter(scorer=lambda t: {}).version == "detoxify-unbiased"


def test_detoxify_adapter_handles_squeezed_scalars():
    # detoxify's predict() squeezes: a one-text batch yields bare floats, not lists
    def scorer(texts):
        res = {k: [0.0] * len(texts) for k in ("identity_attack", "insult", "threat")}
        res["toxicity"] = [0.9 if "bad" in t else 0.1 for t in texts]
        return {k: (v[0] if len(v) == 1 else v) for k, v in res.items()}

    a = DetoxifyAdapter(scorer=scorer, batch_size=2)
    assert a.predict_texts(["bad"]) == ["offensive"]
    assert a.predict_texts(["bad", "ok"]) == ["offensive", "neutral"]
    assert a.predict_texts(["bad", "ok", "bad"]) == ["offensive", "neutral", "offensive"]
