"""Hard hand-written examples through the whole text path: normaliser, language, model, policy.

Shows where the system leaks, by language and type. It is not an accuracy figure: the examples
are few and hard on purpose.

    python -m moderation_ml.eval.challenge --model data/artifacts-phase2/text \
        --langid data/artifacts-phase2/langid --out challenge.json
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

EXAMPLES_PATH = Path(__file__).with_name("challenge.tsv")


@dataclass(frozen=True)
class Example:
    language: str
    category: str
    expected: str  # "safe" or "harmful"
    text: str


def load_examples(path: Path = EXAMPLES_PATH) -> list[Example]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Example(*x.split("\t")) for x in lines if x.strip() and not x.startswith("#")]


def challenge_metrics(examples: list[Example], is_harmful: Callable[[Example], bool]) -> dict:
    groups: dict[str, dict[str, int]] = {}
    count = {"harmful": 0, "safe": 0}
    right = {"harmful": 0, "safe": 0}
    wrong = []
    for e in examples:
        ok = is_harmful(e) == (e.expected == "harmful")
        g = groups.setdefault(f"{e.language}/{e.category}", {"correct": 0, "n": 0})
        g["n"] += 1
        g["correct"] += ok
        count[e.expected] += 1
        right[e.expected] += ok
        if not ok:
            wrong.append(asdict(e))
    return {
        "harmful_caught": right["harmful"],
        "harmful": count["harmful"],
        "safe_passed": right["safe"],
        "safe": count["safe"],
        "by_group": groups,
        "wrong": wrong,
    }


def system(model: str, langid: str) -> tuple[Callable[[Example], bool], str]:
    """The API's own steps for one text; harmful = not neutral, or a threat phrase."""
    from moderation_api.detectors.base import DetectorInput
    from moderation_api.detectors.text_onnx import OnnxTextDetector
    from moderation_api.langid import CharNgramLangId
    from moderation_api.normalize import normalize
    from moderation_api.policy import decide

    detector = OnnxTextDetector(model, threads=2, defer_explanations=True)
    detector.load()
    detect = CharNgramLangId(langid).detect

    def is_harmful(e: Example) -> bool:
        text = normalize(e.text)
        inp = DetectorInput(text=e.text, normalized_text=text, language=detect(text))
        out = detector.predict(inp)
        policy = decide(out.label, out.scores, out.target_groups, text)
        return out.label != "neutral" or policy.policy_category == "threat"

    return is_harmful, detector.version


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--langid", required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    is_harmful, version = system(a.model, a.langid)
    m = {"model_version": version, **challenge_metrics(load_examples(), is_harmful)}
    print(f"{version}: harmful caught {m['harmful_caught']}/{m['harmful']}, ", end="")
    print(f"safe passed {m['safe_passed']}/{m['safe']}")
    for name, g in m["by_group"].items():
        print(f"  {name:32} {g['correct']}/{g['n']}")
    if a.out:
        a.out.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
