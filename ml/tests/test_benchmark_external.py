import json

import pytest

import moderation_ml.eval.benchmark_external as bx
from moderation_ml.eval.adapters.base import CostModel
from moderation_ml.eval.benchmark_external import (
    combine,
    items_hash,
    main,
    markdown_table,
    read_manifests,
    run_system,
    sample_subset,
)
from moderation_ml.schema import Record, write_jsonl


class Keyword:
    def __init__(self, name, **_):
        self.name = name
        self.version = f"{name}-v"

    def predict_texts(self, texts):
        return ["hate" if "scum" in t.lower() else "neutral" for t in texts]


ROWS = [
    ("en", "hate", "they are scum"),
    ("en", "neutral", "nice day"),
    ("ur-Latn", "hate", "ye log scum hain"),
    ("ur-Latn", "neutral", "acha din"),
    ("ur", "neutral", "اچھا دن"),
    ("ur", "hate", "یہ لوگ گندے ہیں"),
]


def _recs(rows=ROWS):
    return [
        Record(id=f"r{i}", dataset="t", text=t, language=lang, label=y, split="test")
        for i, (lang, y, t) in enumerate(rows)
    ]


def test_run_system_blocks(tmp_path):
    r = run_system(Keyword("ours"), _recs(), adversarial_n=6, latency_n=3, cache_dir=tmp_path)
    assert r["system"] == "ours" and r["version"] == "ours-v" and r["n_items"] == 6
    assert r["n_items_total"] == 6 and r["subset"] is None
    assert set(r["macro_f1"]) == {"overall", "en", "ur", "ur-Latn"}
    assert r["macro_f1"]["en"] == 1.0
    assert r["latency_ms"]["n"] == 3 and r["latency_ms"]["median"] >= 0
    assert r["items_sha256"] == items_hash(_recs())
    assert 0 <= r["identity_fpr"] <= 1 and r["identity_max_group"]
    assert isinstance(r["adversarial_mean_drop"], float) and r["suite_sha256"]
    assert r["label_mapping"] == "direct" and r["parse_errors"] == 0
    assert (tmp_path / "ours.jsonl").exists()


def test_items_hash_depends_on_ids_and_labels():
    a = _recs()
    b = _recs()
    b[0].label = "neutral"
    assert items_hash(a) == items_hash(list(reversed(a)))
    assert items_hash(a) != items_hash(b)


def test_combine_adds_cost_and_checks_items():
    a = run_system(Keyword("ours"), _recs(), adversarial_n=6, latency_n=1)
    b = run_system(Keyword("baseline"), _recs(), adversarial_n=6, latency_n=1)
    bench = combine([b, a], {"ours": CostModel("hourly", 3.6)}, date="2026-12-10")
    assert list(bench["systems"]) == ["ours", "baseline"]
    assert bench["systems"]["ours"]["cost_per_1k_usd"] is not None
    assert bench["systems"]["baseline"]["cost_per_1k_usd"] is None
    assert bench["systems"]["baseline"]["cost_basis"] == "unknown"
    assert bench["missing"] == ["detoxify", "llama_guard_3", "shieldgemma"]
    assert "zero-shot" in bench["caveat"] and bench["mapping"]["ours"] == "direct"
    c = run_system(Keyword("detoxify"), _recs(ROWS[:4]), adversarial_n=4, latency_n=1)
    with pytest.raises(ValueError, match="different test items"):
        combine([a, c], {}, date="2026-12-10")


def test_markdown_table_marks_pending():
    a = run_system(Keyword("ours"), _recs(), adversarial_n=6, latency_n=1)
    md = markdown_table(combine([a], {}, date="2026-12-10"))
    assert "| ours | ours-v | " in md
    assert "| shieldgemma | pending |" in md
    assert "Caveat:" in md and "- **detoxify**:" in md


def test_read_manifests(tmp_path):
    (tmp_path / "own.sha256").write_text("abc  n=12\n")
    (tmp_path / "empty.sha256").write_text("")
    assert read_manifests(tmp_path) == {"own": {"sha256": "abc", "n": 12}}


def test_cli_run_and_combine(tmp_path, monkeypatch):
    data = tmp_path / "processed"
    write_jsonl(data / "t.jsonl", _recs())
    monkeypatch.setattr(bx, "build_adapter", lambda name, **kw: Keyword(name))
    run_out = tmp_path / "runs" / "ours.json"
    main(
        [
            "run", "--system", "ours", "--data", str(data), "--out", str(run_out),
            "--adversarial-n", "6", "--latency-n", "2", "--hardware", "laptop CPU",
            "--cache-dir", str(tmp_path / "cache"), "--manifests", str(tmp_path / "none"),
        ]
    )  # fmt: skip
    run = json.loads(run_out.read_text(encoding="utf-8"))
    assert run["hardware"] == "laptop CPU"
    assert run["command"].endswith("--manifests " + str(tmp_path / "none"))
    main(
        [
            "combine", str(run_out), "--out-dir", str(tmp_path / "bench"),
            "--date", "2026-12-10", "--cost", "ours=hourly:3.6",
        ]
    )  # fmt: skip
    bench = json.loads((tmp_path / "bench" / "2026-12-10.json").read_text(encoding="utf-8"))
    assert bench["systems"]["ours"]["cost_basis"].startswith("3.6 USD/h")
    assert (tmp_path / "bench" / "2026-12-10.md").exists()


def _many():
    return [
        Record(
            id=f"{ds}{i}", dataset=ds, text=f"x{i}", language="en", label="neutral", split="test"
        )
        for ds, n in (("a", 30), ("b", 10))
        for i in range(n)
    ]


def test_sample_subset_is_deterministic_and_stratified():
    recs = _many()
    s1 = sample_subset(recs, 20)
    s2 = sample_subset(list(reversed(recs)), 20)
    assert [r.id for r in s1] == [r.id for r in s2] and len(s1) == 20
    assert sum(r.dataset == "a" for r in s1) == 15 and sum(r.dataset == "b" for r in s1) == 5
    assert sample_subset(recs, 100) == sorted(recs, key=lambda r: r.id)


def test_run_system_records_subset():
    r = run_system(
        Keyword("ours"), _recs(), adversarial_n=6, latency_n=1, n_items_total=60, subset="x"
    )
    assert r["n_items"] == 6 and r["n_items_total"] == 60 and r["subset"] == "x"


def test_cli_max_items_and_relative_command(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_jsonl(tmp_path / "processed" / "t.jsonl", _many())
    monkeypatch.setattr(bx, "build_adapter", lambda name, **kw: Keyword(name))
    out = tmp_path / "runs" / "ours.json"
    main(
        [
            "run", "--system", "ours", "--data", str(tmp_path / "processed"), "--out", str(out),
            "--max-items", "8", "--adversarial-n", "4", "--latency-n", "1",
            "--cache-dir", "cache", "--manifests", "none",
        ]
    )  # fmt: skip
    run = json.loads(out.read_text(encoding="utf-8"))
    assert run["n_items"] == 8 and run["n_items_total"] == 40 and "dataset" in run["subset"]
    assert str(tmp_path) not in run["command"] and "--data processed" in run["command"]
    assert "--max-items 8" in run["command"]


class Flaky(Keyword):
    errors = 0

    def predict_texts(self, texts):
        self.errors += sum("scum" in t for t in texts)
        return super().predict_texts(texts)


def test_parse_errors_count_scored_items_once(tmp_path):
    recs = _recs()
    plain = run_system(Flaky("llama_guard_3"), recs, adversarial_n=6, latency_n=6)
    cached = run_system(
        Flaky("llama_guard_3"), recs, adversarial_n=6, latency_n=6, cache_dir=tmp_path
    )
    assert plain["parse_errors"] == 2 and cached["parse_errors"] == 2


class AlwaysHarassment:
    """Predicts a class that never occurs in the gold labels of the ur slice."""

    def __init__(self, name):
        self.name = name
        self.version = "v"

    def predict_texts(self, texts):
        return ["harassment"] * len(texts)


def test_macro_f1_uses_gold_labels_of_the_slice():
    from moderation_ml.eval.benchmark_external import gold_macro_f1

    gold = ["hate", "neutral", "neutral"]
    # An extra predicted class must not change the denominator.
    assert gold_macro_f1(gold, ["hate", "neutral", "neutral"]) == 1.0
    assert gold_macro_f1(gold, ["hate", "neutral", "harassment"]) == gold_macro_f1(
        gold, ["hate", "neutral", "offensive"]
    )
    # Two gold labels, so the mean has two terms: hate F1 = 0, neutral F1 = 1 -> 0.5.
    assert gold_macro_f1(["hate", "neutral"], ["harassment", "neutral"]) == pytest.approx(0.5)
    assert gold_macro_f1(["hate", "neutral"], ["neutral", "neutral"]) == pytest.approx(1 / 3)


def test_run_records_the_macro_f1_definition_and_ignores_predicted_only_labels():
    recs = _recs([("ur", "neutral", "a"), ("ur", "hate", "scum b")])
    r = run_system(AlwaysHarassment("detoxify"), recs, adversarial_n=2, latency_n=1)
    assert r["macro_f1_labels"] == "gold labels of the slice"
    assert r["macro_f1"]["ur"] == 0.0  # two gold labels, both missed, no third term
    assert r["per_dataset_macro_f1"]["t"] == 0.0


def test_combine_refuses_other_macro_f1_definitions():
    a = run_system(Keyword("ours"), _recs(), adversarial_n=6, latency_n=1)
    b = run_system(Keyword("baseline"), _recs(), adversarial_n=6, latency_n=1)
    b["macro_f1_labels"] = "labels in gold or predictions"
    with pytest.raises(ValueError, match="macro-F1"):
        combine([a, b], {}, date="2026-12-10")
    del b["macro_f1_labels"]
    with pytest.raises(ValueError, match="macro-F1"):
        combine([a, b], {}, date="2026-12-10")
    ok = combine([a], {}, date="2026-12-10")
    assert ok["macro_f1_labels"] == "gold labels of the slice"
    assert "gold labels" in markdown_table(ok)


class Counting(Keyword):
    def __init__(self, name):
        super().__init__(name)
        self.calls = []

    def predict_texts(self, texts):
        self.calls.append(list(texts))
        return super().predict_texts(texts)


def test_latency_is_a_stratified_sample_after_one_warmup_call():
    recs = _many()
    a = Counting("ours")
    r = run_system(a, recs, adversarial_n=4, latency_n=8)
    singles = [c[0] for c in a.calls if len(c) == 1]
    # The last latency_n + 1 single-text calls are the warm-up and the sample.
    tail = singles[-9:]
    warm, sample = tail[0], tail[1:]
    assert len(sample) == 8 and r["latency_ms"]["n"] == 8
    by_text = {x.text: x.dataset for x in recs}
    expected = [x.text for x in sample_subset(recs, 8)]
    assert sorted(sample) == sorted(expected)  # fixed sample, same for every system
    assert {by_text[t] for t in sample} == {"a", "b"}
    assert warm in by_text
    assert r["latency_sample"].startswith("8 items")


def test_cli_rejects_an_unknown_cost_system(tmp_path):
    run = tmp_path / "r.json"
    r = run_system(Keyword("ours"), _recs(), adversarial_n=6, latency_n=1)
    run.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["combine", str(run), "--out-dir", str(tmp_path / "o"), "--cost", "oruss=per_1k:1"])
