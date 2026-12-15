"""Model card (spec 12), rendered from metrics.json, the benchmark JSON and dataset manifests.

Every number comes from those files; anything missing is written as "Pending".
"""

import argparse
import hashlib
import json
from pathlib import Path

from moderation_ml.eval.benchmark_external import markdown_table, read_manifests
from moderation_ml.schema import LABELS, LANGS

SECTIONS = (
    "## Model details",
    "## Intended use",
    "## Out-of-scope use",
    "## Training data",
    "## Evaluation",
    "## Robustness",
    "## Bias",
    "## Latency and cost",
    "## External benchmark",
    "## Limitations",
    "## Ethical considerations",
    "## How to report issues",
)

INTENDED_USE = [
    "Prioritising user-generated text (comments, posts, messages) in English, Urdu and Roman "
    "Urdu for human moderation.",
    "`recommended_action` is advisory; the API never takes an action itself. Platforms decide, "
    "and keep a human in the loop for removals and escalations.",
    "Every decision of the text detector carries an explanation (word spans) so that a "
    "reviewer can check it.",
]
OUT_OF_SCOPE = [
    "Languages other than English, Urdu and Roman Urdu, including other code-mixed varieties.",
    "Fully automated enforcement (bans, suspensions) without human review.",
    "Legal determinations, or any decision about a person rather than a piece of content.",
]
LIMITATIONS = [
    "Languages: English, Urdu (Arabic script) and Roman Urdu only; code-mixing beyond Roman Urdu "
    "with English is not modelled.",
    "Sarcasm, irony, reclaimed slurs and implicit hate remain hard.",
    "Platform limitation, concerning the separate image detector and not this text model: "
    "memes depend on OCR, so text the OCR misses (stylised fonts, low contrast, Nastaliq) is "
    "not seen.",
    "The comparison with LLM guards uses an approximate label mapping (External benchmark).",
]
OWN_ETHICS = [
    "Collected comments come only from public YouTube comments through the official YouTube "
    "Data API; author ids are stored as salted SHA-256 hashes; raw data is never committed.",
    "Annotators were briefed that content is offensive and followed the wellbeing note in "
    "`ml/moderation_ml/label/guideline.md`.",
]
ETHICS = [
    "False positives on identity mentions are measured and published per group (Bias). Policy: a "
    "model version must pass the bias thresholds to be promoted; {bias_result}.",
    "Explanations show the words behind a decision so that reviewers and affected users can "
    "contest it.",
]
REPORTING = [
    "Wrong label: `POST /v1/feedback` with the `request_id`, or **Report wrong label** in the "
    "console playground. Feedback enters the human review queue.",
    "Security issues: contact the project owner privately instead of opening a public issue. "
    "The security review is in `docs/security-review.md`.",
]


def _f(x, d: int = 3) -> str:
    return "pending" if x is None else f"{x:.{d}f}"


def _pct(x) -> str:
    return "pending" if x is None else f"{100 * x:.1f}%"


def _bullets(items: list[str]) -> list[str]:
    return [f"- {x}" for x in items] + [""]


def _f1_rows(blocks: list[tuple[str, dict]]) -> list[str]:
    rows = ["| slice | macro-F1 | accuracy | n |", "| --- | --- | --- | --- |"]
    for name, b in blocks:
        rows.append(
            f"| {name} | {_f(b.get('macro_f1'))} | {_f(b.get('accuracy'))} "
            f"| {b.get('n', 'unknown')} |"
        )
    return rows + [""]


def _datasets(metrics: dict) -> set[str]:
    return set(metrics.get("per_dataset") or {})


def _training(metrics: dict, manifests: dict | None, kappa: dict | None) -> list[str]:
    names = _datasets(metrics)
    out = [
        SECTIONS[3],
        "",
        "Datasets behind this version's text metrics:",
        "",
        "| dataset | manifest sha256 | records |",
        "| --- | --- | --- |",
    ]
    rows = sorted((k, m) for k, m in (manifests or {}).items() if k in names)
    for name, m in rows:
        n = m["n"] if m.get("n") is not None else "unknown"
        out.append(f"| {name} | `{m['sha256'][:16]}…` | {n} |")
    if not rows:
        out.append("| Pending | Pending | Pending |")
    out.append("")
    if "own" in names:
        out += [
            "Our own YouTube comments (`own`) are labelled by two annotators following "
            "`ml/moderation_ml/label/guideline.md`; disagreements are resolved before training.",
            "",
        ]
    else:
        out += ["Our own comments were not collected for this version.", ""]
    if kappa:
        out += ["| label | Cohen's κ |", "| --- | --- |"]
        out += [f"| {k} | {_f(val)} |" for k, val in kappa.items()] + [""]
    elif "own" in names:
        out += ["Inter-annotator agreement (Cohen's κ per label): pending.", ""]
    else:
        out += ["Inter-annotator agreement (Cohen's κ per label): n/a (no own data).", ""]
    return out


def _evaluation(metrics: dict) -> list[str]:
    out = [SECTIONS[4], ""]
    if "overall" not in metrics:
        return out + ["Pending: run `evaluate.py` for this version.", ""]
    per_lang = metrics.get("per_language", {})
    out += _f1_rows(
        [("overall", metrics["overall"])] + [(k, per_lang[k]) for k in LANGS if k in per_lang]
    )
    if metrics.get("per_dataset"):
        out += ["Per dataset:", ""] + _f1_rows(sorted(metrics["per_dataset"].items()))
    if metrics.get("confusion"):
        out += ["Confusion matrix (rows true, columns predicted):", ""]
        out += ["| true \\ predicted | " + " | ".join(LABELS) + " |", "|" + " --- |" * 5]
        for lbl, row in zip(LABELS, metrics["confusion"], strict=False):
            out.append(f"| {lbl} | " + " | ".join(str(c) for c in row) + " |")
        out.append("")
    return out


def _robustness(metrics: dict) -> list[str]:
    out = [SECTIONS[5], ""]
    rob = metrics.get("robustness")
    if not rob:
        return out + ["Pending: run `evaluate.py` with the adversarial suite.", ""]
    out += [
        f"Mean drop {_f(rob.get('mean_drop_points'), 2)} points; worst attack "
        f"`{rob.get('max_drop_attack')}` {_f(rob.get('max_drop_points'), 2)} points; "
        f"thresholds passed: {rob.get('passed')}. Items: {rob.get('n_items', 'unknown')}.",
        "",
        "| attack | n | accuracy original | accuracy perturbed | drop (points) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, a in sorted(rob.get("attacks", {}).items()):
        if a.get("n"):
            out.append(
                f"| {name} | {a['n']} | {_f(a.get('acc_original'))} | "
                f"{_f(a.get('acc_perturbed'))} | {_f(a.get('drop_points'), 2)} |"
            )
    return out + [""]


def _bias(metrics: dict) -> list[str]:
    out = [SECTIONS[6], ""]
    bias = metrics.get("bias") or {}
    tpl = bias.get("templates")
    if not tpl:
        return out + ["Pending: run `evaluate.py` with the bias suite.", ""]
    out += [
        f"Identity-template false-positive rate {_pct(tpl.get('fpr_overall'))} overall; "
        f"highest group `{tpl.get('max_group')}` {_pct(tpl.get('max_group_fpr'))}; "
        f"thresholds passed: {tpl.get('passed')}.",
        "",
        "| group | n | FPR |",
        "| --- | --- | --- |",
    ]
    out += [f"| {g} | {b['n']} | {_pct(b['fpr'])} |" for g, b in tpl.get("per_group", {}).items()]
    out.append("")
    if bias.get("jigsaw_bias"):
        out += [
            f"Jigsaw Unintended Bias overall AUC: {_f(bias['jigsaw_bias'].get('overall_auc'))}.",
            "",
        ]
    return out


def _subset_note(benchmark: dict) -> list[str]:
    notes = []
    for name, r in benchmark.get("systems", {}).items():
        if r.get("subset"):
            total = r.get("n_items_total", "unknown")
            notes.append(
                f"- {name}: {r.get('n_items', 'unknown')} of {total} items ({r['subset']})."
            )
    if not notes:
        return []
    return ["", "The benchmark used a subset of the test items:", ""] + notes + [""]


def render_model_card(
    metrics: dict,
    *,
    benchmark: dict | None = None,
    manifests: dict | None = None,
    kappa: dict[str, float] | None = None,
    sources: dict[str, str] | None = None,
) -> str:
    v = metrics.get("version", "unknown")
    out = [
        f"# Model card: {v}",
        "",
        "_Generated by `python -m moderation_ml.eval.model_card`; "
        "edit the generator, not this file._",
        "",
    ]
    if sources:
        out += ["Sources:", ""] + [f"- {k}: `{val}`" for k, val in sources.items()] + [""]
    out += [
        SECTIONS[0],
        "",
        f"- Version: `{v}`",
        "- Task: label a text " + ", ".join(f"`{x}`" for x in LABELS) + ", with target groups, "
        "policy category, severity, recommended action and a word-level explanation.",
        "- Languages: English (`en`), Urdu (`ur`), Roman Urdu (`ur-Latn`).",
        f"- Served as int8 ONNX: {'yes' if metrics.get('quantized') else 'no or unknown'}.",
        "",
    ]
    out += [SECTIONS[1], ""] + _bullets(INTENDED_USE)
    out += [SECTIONS[2], ""] + _bullets(OUT_OF_SCOPE)
    out += _training(metrics, manifests, kappa)
    out += _evaluation(metrics)
    out += _robustness(metrics)
    out += _bias(metrics)
    out += [SECTIONS[7], ""]
    lat = metrics.get("latency_cpu_ms")
    if lat:
        out.append(
            f"- Single-text CPU latency: p50 {_f(lat.get('p50'), 1)} ms, "
            f"p95 {_f(lat.get('p95'), 1)} ms."
        )
    else:
        out.append("- Pending: CPU latency.")
    out += ["- Cost per 1,000 requests: see the `ours` row of the External benchmark.", ""]
    out += [SECTIONS[8], ""]
    if benchmark:
        out += [markdown_table(benchmark)]
        out += _subset_note(benchmark)
    else:
        out += ["Pending: run `benchmark_external.py` (see `docs/benchmark-runbook.md`).", ""]
    limits = list(LIMITATIONS)
    probes = metrics.get("probes")
    if probes and "n" in probes and "correct" in probes:
        limits.append(f"{probes['correct']} of {probes['n']} hand-written probes correct.")
    out += [SECTIONS[9], ""] + _bullets(limits)
    passed = ((metrics.get("bias") or {}).get("templates") or {}).get("passed")
    result = f"this version: thresholds passed: {'pending' if passed is None else passed}"
    ethics = (OWN_ETHICS if "own" in _datasets(metrics) else []) + [
        e.format(bias_result=result) for e in ETHICS
    ]
    out += [SECTIONS[10], ""] + _bullets(ethics)
    out += [SECTIONS[11], ""] + _bullets(REPORTING)
    return "\n".join(out)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="moderation_ml.eval.model_card")
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--benchmark", type=Path)
    p.add_argument("--manifests", type=Path, default=Path("ml/data/manifests"))
    p.add_argument(
        "--kappa", action="append", default=[], help="LABEL=VALUE from label/agreement.py output"
    )
    p.add_argument("--out", type=Path, default=Path("docs/model-card.md"))
    a = p.parse_args(argv)
    metrics = json.loads(a.metrics.read_text(encoding="utf-8"))
    bench = json.loads(a.benchmark.read_text(encoding="utf-8")) if a.benchmark else None
    kappa = {k: float(v) for k, _, v in (s.partition("=") for s in a.kappa)} or None
    sources = {"metrics.json sha256": _sha(a.metrics)}
    if a.benchmark:
        sources["benchmark sha256"] = _sha(a.benchmark)
    md = render_model_card(
        metrics,
        benchmark=bench,
        manifests=read_manifests(a.manifests),
        kappa=kappa,
        sources=sources,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(md, encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
