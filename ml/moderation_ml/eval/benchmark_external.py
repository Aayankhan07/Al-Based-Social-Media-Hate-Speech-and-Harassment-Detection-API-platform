"""External benchmark (spec 12).

`run` scores one system on the test split, the adversarial suite and the identity templates
(on whatever machine it needs); `combine` merges runs, refuses runs over different items and
adds cost per 1,000 requests from owner-supplied prices.
"""

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from sklearn.metrics import f1_score

from moderation_ml.eval.adapters import SYSTEMS, build_adapter
from moderation_ml.eval.adapters.base import CachedAdapter, CostModel, parse_cost
from moderation_ml.eval.adapters.mapping import MAPPING_DOC
from moderation_ml.eval.adversarial import robustness_metrics, sample_balanced
from moderation_ml.eval.bias import bias_metrics, build_items
from moderation_ml.eval.evaluate import measure_latency, predict_batched
from moderation_ml.schema import LABELS, LANGS, Record, read_jsonl

CAVEAT = (
    "The LLM guards (Llama Guard 3, ShieldGemma) are zero-shot on our taxonomy, so their label "
    "mapping is approximate; the mapping is published to make the comparison reproducible."
)


# DECISION: evaluate.py averages over the labels in gold OR predictions, so a system that
# predicts a class absent from a slice (ur and ur-Latn have no harassment) gets a different
# denominator. The benchmark fixes it to the gold labels of the slice for every system; its
# numbers can therefore differ from metrics.json, which evaluate.py still writes unchanged.
MACRO_F1_LABELS = "gold labels of the slice"
MACRO_F1_NOTE = (
    "Macro-F1 here averages over the labels that occur in the gold labels of each slice "
    "(overall, language, dataset), the same for every system; it can differ from the "
    "macro-F1 in a model's metrics.json, which averages over labels in gold or predictions."
)


def gold_macro_f1(y: list[str], pred: list[str]) -> float:
    present = [lbl for lbl in LABELS if lbl in set(y)]
    return float(f1_score(y, pred, labels=present, average="macro", zero_division=0))


def _macro_f1_blocks(recs: list[Record], preds: list[str]) -> tuple[dict, dict]:
    def over(keyfn) -> dict:
        groups: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
        for r, p in zip(recs, preds, strict=True):
            groups[keyfn(r)][0].append(r.label)
            groups[keyfn(r)][1].append(p)
        return {k: gold_macro_f1(*v) for k, v in sorted(groups.items())}

    by_lang = over(lambda r: r.language)
    overall = gold_macro_f1([r.label for r in recs], preds)
    return {"overall": overall} | {k: by_lang[k] for k in LANGS if k in by_lang}, over(
        lambda r: r.dataset
    )


def items_hash(recs: list[Record]) -> str:
    h = hashlib.sha256()
    for r in sorted(recs, key=lambda r: r.id):
        h.update(f"{r.id}\t{r.label}\n".encode())
    return h.hexdigest()


def sample_subset(recs: list[Record], n: int, seed: int = 42) -> list[Record]:
    """Deterministic sample of about n records, stratified by dataset (largest remainders)."""
    if n >= len(recs):
        return sorted(recs, key=lambda r: r.id)
    by: dict[str, list[Record]] = defaultdict(list)
    for r in sorted(recs, key=lambda r: r.id):
        by[r.dataset].append(r)
    exact = {k: n * len(v) / len(recs) for k, v in by.items()}
    take = {k: int(x) for k, x in exact.items()}
    for k in sorted(by, key=lambda k: (-(exact[k] - take[k]), k))[: n - sum(take.values())]:
        take[k] += 1
    out: list[Record] = []
    for k in sorted(by):
        out += random.Random(f"{seed}:{k}").sample(by[k], take[k])
    return sorted(out, key=lambda r: r.id)


def _portable(argv: list[str]) -> list[str]:
    """Paths under the working directory as relative posix paths; others stay as given."""
    cwd = Path.cwd().resolve()
    out = []
    for tok in argv:
        if os.path.isabs(tok):
            try:
                tok = Path(tok).resolve().relative_to(cwd).as_posix()
            except ValueError:
                pass
        out.append(tok)
    return out


def read_manifests(d: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(d.glob("*.sha256")):
        parts = p.read_text(encoding="utf-8").split()
        if parts:
            n = next((int(x[2:]) for x in parts[1:] if x.startswith("n=")), None)
            if n is None and len(parts) >= 3 and parts[1].isdigit():
                n = int(parts[1])  # "10000 records" / "1200 sessions"
            out[p.stem] = {"sha256": parts[0], "n": n}
    return out


def run_system(
    adapter,
    recs: list[Record],
    *,
    adversarial_n: int = 500,
    latency_n: int = 100,
    batch_size: int = 32,
    cache_dir: Path | None = None,
    hardware: str = "",
    command: str = "",
    manifests: dict | None = None,
    n_items_total: int | None = None,
    subset: str | None = None,
) -> dict:
    pred = CachedAdapter(adapter, cache_dir / f"{adapter.name}.jsonl") if cache_dir else adapter

    def predict(texts: list[str]) -> list[str]:
        return predict_batched(pred, texts, batch_size)

    errors_before = getattr(pred, "errors", 0)
    macro_f1, per_dataset_f1 = _macro_f1_blocks(recs, predict([r.text for r in recs]))
    # DECISION: parse errors are the ones met while scoring the test items (once each); the
    # CachedAdapter counter also grows on the adversarial, identity and repeat calls.
    parse_errors = getattr(pred, "errors", 0) - errors_before
    rob = robustness_metrics(sample_balanced(recs, adversarial_n), predict)
    items = build_items()
    tpl = bias_metrics(items, predict([i.text for i in items]))["templates"]
    # Latency on the uncached adapter (the cache would make repeat texts free), over the same
    # fixed stratified sample for every system. One discarded call first, so that loading the
    # model is not part of the sample.
    sample = sample_subset(recs, latency_n)
    if sample:
        adapter.predict_texts([sample[0].text])
    lat = measure_latency(adapter, [r.text for r in sample], latency_n)
    return {
        "system": adapter.name,
        "version": getattr(adapter, "version", adapter.name),
        "hub_id": getattr(adapter, "hub_id", None),
        "hardware": hardware,
        "n_items": len(recs),
        "n_items_total": n_items_total if n_items_total is not None else len(recs),
        "subset": subset,
        "items_sha256": items_hash(recs),
        "suite_sha256": rob["suite_sha256"],
        "macro_f1_labels": MACRO_F1_LABELS,
        "macro_f1": macro_f1,
        "per_dataset_macro_f1": per_dataset_f1,
        "identity_fpr": tpl["fpr_overall"],
        "identity_max_group_fpr": tpl["max_group_fpr"],
        "identity_max_group": tpl["max_group"],
        "adversarial_mean_drop": float(rob["mean_drop_points"]),
        "adversarial_max_drop": float(rob["max_drop_points"]),
        "adversarial_max_attack": rob["max_drop_attack"],
        "latency_sample": (
            f"{len(sample)} items, stratified by dataset, seed 42, after one discarded warm-up call"
        ),
        "latency_ms": {"median": float(statistics.median(lat)) if lat else None, "n": len(lat)},
        "parse_errors": parse_errors,
        "label_mapping": MAPPING_DOC.get(adapter.name, "direct"),
        "command": command,
        "manifests": manifests or {},
    }


def combine(runs: list[dict], costs: dict[str, CostModel], date: str) -> dict:
    if not runs:
        raise ValueError("no runs to combine")
    ref = runs[0]
    for key in ("items_sha256", "suite_sha256"):
        bad = [r["system"] for r in runs if r[key] != ref[key]]
        if bad:
            raise ValueError(
                f"{', '.join(bad)} used different test items than {ref['system']} ({key}); "
                "rerun on the same data"
            )
    bad = [r["system"] for r in runs if r.get("macro_f1_labels") != MACRO_F1_LABELS]
    if bad:
        raise ValueError(
            f"{', '.join(bad)} do not record macro-F1 over the {MACRO_F1_LABELS}; "
            "the macro-F1 definition differs, so rerun with the current code"
        )
    systems = {}
    for r in runs:
        cost = costs.get(r["system"], CostModel("unknown"))
        systems[r["system"]] = r | {
            "cost_per_1k_usd": cost.per_1k(r["latency_ms"]["median"]),
            "cost_basis": cost.describe(),
        }
    return {
        "date": date,
        "items_sha256": ref["items_sha256"],
        "suite_sha256": ref["suite_sha256"],
        "macro_f1_labels": MACRO_F1_LABELS,
        "systems": {k: systems[k] for k in SYSTEMS if k in systems},
        "missing": [s for s in SYSTEMS if s not in systems],
        "caveat": CAVEAT,
        "mapping": MAPPING_DOC,
    }


def _f(x, d: int = 3) -> str:
    return "pending" if x is None else f"{x:.{d}f}"


def markdown_table(bench: dict) -> str:
    rows = [
        "| system | version | macro-F1 overall | en | ur | ur-Latn | identity FPR "
        "| adversarial mean drop (points) | median latency (ms) | cost / 1,000 requests (USD) "
        "| hardware |",
        "|" + " --- |" * 11,
    ]
    for name in SYSTEMS:
        r = bench["systems"].get(name)
        if r is None:
            rows.append(f"| {name} | " + " | ".join(["pending"] * 10) + " |")
            continue
        f1 = r["macro_f1"]
        cells = [
            name,
            r["version"],
            _f(f1.get("overall")),
            _f(f1.get("en")),
            _f(f1.get("ur")),
            _f(f1.get("ur-Latn")),
            _f(r["identity_fpr"]),
            _f(r["adversarial_mean_drop"], 2),
            _f(r["latency_ms"]["median"], 1),
            _f(r.get("cost_per_1k_usd"), 4),
            r["hardware"] or "pending",
        ]
        rows.append("| " + " | ".join(cells) + " |")
    rows += ["", "Label mapping:", ""]
    rows += [f"- **{k}**: {v}" for k, v in bench["mapping"].items()]
    rows += ["", f"Caveat: {bench['caveat']}", "", f"Macro-F1: {MACRO_F1_NOTE}"]
    return "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="moderation_ml.eval.benchmark_external")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="score one system")
    r.add_argument("--system", choices=SYSTEMS, required=True)
    r.add_argument("--data", type=Path, default=Path("data/processed"))
    r.add_argument("--split", default="test")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--artifact", type=Path, help="ours: ONNX artifact; baseline: TF-IDF artifact")
    r.add_argument("--hub-id", help="override the spec's Hugging Face id")
    r.add_argument("--device", default="cpu")
    r.add_argument("--load-in-8bit", action="store_true")
    r.add_argument("--shieldgemma-prompt", type=Path)
    r.add_argument("--hardware", default="", help="where this ran, e.g. 'Colab T4'")
    r.add_argument("--cache-dir", type=Path, default=Path("ml/artifacts/benchmark/cache"))
    r.add_argument("--manifests", type=Path, default=Path("ml/data/manifests"))
    r.add_argument("--max-items", type=int, help="score a deterministic sample of N items")
    r.add_argument("--adversarial-n", type=int, default=500)
    r.add_argument("--latency-n", type=int, default=100)
    r.add_argument("--batch-size", type=int, default=32)
    c = sub.add_parser("combine", help="merge runs into the comparison table")
    c.add_argument("runs", nargs="+", type=Path)
    c.add_argument("--out-dir", type=Path, default=Path("ml/artifacts/benchmark"))
    c.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    c.add_argument(
        "--cost",
        action="append",
        default=[],
        help="SYSTEM=hourly:<usd> or SYSTEM=per_1k:<usd>, from the provider's published price",
    )
    a = p.parse_args(argv)
    if a.cmd == "run":
        recs = [
            x for f in sorted(a.data.glob("*.jsonl")) for x in read_jsonl(f) if x.split == a.split
        ]
        if not recs:
            p.error(f"no {a.split} records in {a.data}")
        total, subset = len(recs), None
        if a.max_items is not None:
            if a.max_items < 1:
                p.error("--max-items must be at least 1")
            if a.max_items < total:
                recs = sample_subset(recs, a.max_items)
                subset = f"{len(recs)} of {total} items, stratified by dataset, seed 42"
        adapter = build_adapter(
            a.system,
            artifact=a.artifact,
            hub_id=a.hub_id,
            device=a.device,
            load_in_8bit=a.load_in_8bit,
            shieldgemma_prompt=a.shieldgemma_prompt,
        )
        out = run_system(
            adapter,
            recs,
            adversarial_n=a.adversarial_n,
            latency_n=a.latency_n,
            batch_size=a.batch_size,
            cache_dir=a.cache_dir,
            hardware=a.hardware,
            command="python -m moderation_ml.eval.benchmark_external " + " ".join(_portable(argv)),
            manifests=read_manifests(a.manifests),
            n_items_total=total,
            subset=subset,
        )
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
        keys = ("system", "n_items", "macro_f1", "identity_fpr", "adversarial_mean_drop")
        print(json.dumps({k: out[k] for k in keys} | {"latency_ms": out["latency_ms"]}, indent=2))
        return
    costs = {}
    for spec in a.cost:
        name, _, basis = spec.partition("=")
        if name not in SYSTEMS:
            p.error(f"--cost names unknown system {name!r}; choose from {', '.join(SYSTEMS)}")
        costs[name] = parse_cost(basis)
    bench = combine([json.loads(x.read_text(encoding="utf-8")) for x in a.runs], costs, a.date)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"{a.date}.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    (a.out_dir / f"{a.date}.md").write_text(markdown_table(bench), encoding="utf-8")
    print(markdown_table(bench))


if __name__ == "__main__":
    main()
