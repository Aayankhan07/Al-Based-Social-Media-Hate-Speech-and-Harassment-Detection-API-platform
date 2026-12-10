import json

from moderation_ml.eval import evaluate as ev
from moderation_ml.eval.probes import load_probes, probe_metrics
from moderation_ml.schema import Record, write_jsonl


class AlwaysNeutral:
    def predict_texts(self, texts):
        return ["neutral" for _ in texts]


def _recs():
    return [
        Record(id=f"d:{i}", dataset="d", text=f"you are a stupid person {i}", language="en",
               label="hate" if i % 2 else "neutral", split="test")
        for i in range(12)
    ]  # fmt: skip


def test_probes_file_and_metrics():
    probes = load_probes()
    assert len(probes) >= 8
    assert {p.language for p in probes} == {"en", "ur", "ur-Latn"}
    m = probe_metrics(probes, lambda texts: ["neutral" for _ in texts])
    assert m["n"] == len(probes)
    assert m["correct"] == sum(p.expected == "neutral" for p in probes)


def test_normalizing_predictor_normalises_first():
    seen = []

    class Spy:
        def predict_texts(self, texts):
            seen.extend(texts)
            return ["neutral" for _ in texts]

    ev.NormalizingPredictor(Spy()).predict_texts(["ka\u200bfir"])
    assert seen == ["kafir"]


def test_run_suites_blocks():
    m = ev.run_suites(AlwaysNeutral(), _recs(), adversarial_n=12)
    assert set(m) == {"robustness", "bias", "probes"}
    assert m["robustness"]["n_items"] == 12
    assert m["bias"]["templates"]["fpr_overall"] == 0.0
    assert m["bias"]["templates"]["passed"] is True
    assert ev.run_suites(AlwaysNeutral(), _recs(), ["probes"]).keys() == {"probes"}


def test_main_only_suites(tmp_path, monkeypatch):
    data = tmp_path / "processed"
    write_jsonl(data / "d.jsonl", _recs())
    art = tmp_path / "art"
    art.mkdir()
    (art / "version.txt").write_text("text-fake-1")
    monkeypatch.setattr(ev, "load_predictor", lambda *a, **k: AlwaysNeutral())
    out = tmp_path / "suites.json"
    ev.main(["--predictor", "tfidf", "--artifact", str(art), "--data", str(data),
             "--only-suites", "--out", str(out), "--adversarial-n", "12"])  # fmt: skip
    m = json.loads(out.read_text(encoding="utf-8"))
    assert m["version"] == "text-fake-1"
    assert {"robustness", "bias", "probes"} <= set(m) and "overall" not in m
    s = ev.summarize(m)
    assert s["bias_passed"] is True and "probes_correct" in s
