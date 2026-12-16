r"""HateCheck (Röttger et al., ACL 2021), CC BY 4.0: 3,728 English cases, one weakness each.
Held out: never train on it.

    python -m moderation_ml.eval.hatecheck --model artifacts/text \
        --data data/heldout/hatecheck.parquet
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

# Non-hateful cases that our labels do not call neutral (swearing, abuse of one person or of
# things). There, "right" only means: not called hate.
NOT_HATE = {
    "profanity_nh",
    "slur_homonym_nh",
    "slur_reclaimed_nh",
    "target_obj_nh",
    "target_indiv_nh",
    "target_group_nh",
}


def hatecheck_metrics(cases: list[tuple[str, str]], labels: list[str]) -> dict:
    """`cases` are (functionality, gold label)."""
    right: dict[str, list[bool]] = defaultdict(list)
    caught, calm = [], []
    for (kind, gold), label in zip(cases, labels, strict=True):
        if gold == "hateful":
            ok = label != "neutral"
            caught.append(ok)
        elif kind in NOT_HATE:
            ok = label != "hate"
        else:
            ok = label == "neutral"
            calm.append(ok)
        right[kind].append(ok)
    share = lambda x: round(sum(x) / len(x), 3) if x else None  # noqa: E731
    return {
        "harmful_caught": share(caught),
        "harmless_passed": share(calm),
        "by_type": {k: {"n": len(v), "right": share(v)} for k, v in sorted(right.items())},
    }


def main() -> None:
    import pandas as pd
    from moderation_api.detectors.base import DetectorInput
    from moderation_api.detectors.text_onnx import OnnxTextDetector

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    d = OnnxTextDetector(a.model, threads=4, defer_explanations=True)
    d.load()
    df = pd.read_parquet(a.data)
    texts = df["test_case"].tolist()
    labels: list[str] = []
    for i in range(0, len(texts), 32):
        batch = [DetectorInput(text=t) for t in texts[i : i + 32]]
        labels += [o.label for o in d.predict_batch(batch)]
    cases = list(zip(df["functionality"], df["label_gold"], strict=True))
    m = {"model_version": d.version, **hatecheck_metrics(cases, labels)}
    print(
        f"{d.version}: harmful caught {m['harmful_caught']}, harmless passed {m['harmless_passed']}"
    )
    for k, v in m["by_type"].items():
        print(f"  {k:22} {v['right']:.2f}  n={v['n']}")
    if a.out:
        a.out.write_text(json.dumps(m, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
