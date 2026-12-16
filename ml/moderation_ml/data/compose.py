"""Puts the training mix together: no held-out text in training, and a fair share per language.

python -m moderation_ml.data.compose --raw data/processed --out data/processed-v3
"""

import argparse
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from moderation_ml.data.split import SEED, write_manifest
from moderation_ml.eval.challenge import load_examples
from moderation_ml.normalize import dedupe_key
from moderation_ml.schema import Record, read_jsonl, write_jsonl

# Most training items per (dataset, language, label); anything not listed is kept whole.
CAPS: dict[tuple[str, str, str], int] = {
    ("jigsaw", "en", "neutral"): 30_000,
    ("davidson", "en", "offensive"): 8_000,
    ("dynahate", "en", "hate"): 14_000,
    ("dynahate", "en", "neutral"): 14_000,
    ("sbic", "en", "hate"): 5_000,
    ("mhs", "en", "hate"): 4_000,
    ("mhs", "en", "neutral"): 4_000,
    ("rut", "ur-Latn", "neutral"): 14_000,
    ("rut", "ur", "neutral"): 14_000,
}


def _words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", dedupe_key(text)))


def drop_leaks(records: list[Record], held_out: Iterable[str] = ()) -> list[Record]:
    """Removes training items with the same words as a dev or test item or a held-out text,
    and repeats inside training."""
    seen = {_words(t) for t in held_out} | {_words(r.text) for r in records if r.split != "train"}
    out = []
    for r in records:
        if r.split == "train":
            key = _words(r.text)
            if not key or key in seen:
                continue
            seen.add(key)
        out.append(r)
    return out


def balance(records: list[Record], caps: dict[tuple[str, str, str], int]) -> list[Record]:
    groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for r in records:
        if r.split == "train":
            groups[r.dataset, r.language, r.label].append(r.id)
    drop: set[str] = set()
    for key, ids in groups.items():
        cap = caps.get(key)
        if cap is not None and len(ids) > cap:
            random.Random(f"{SEED}{key}").shuffle(ids)
            drop |= set(ids[cap:])
    return [r for r in records if r.id not in drop]


def repeat_written(records: list[Record], single: int = 6, group: int = 2) -> list[Record]:
    """The sentences written for this project are few, so training sees them more than once (the
    random attacks of `--augment adversarial` vary them). Sentences filled with group names
    already come in many versions and repeat less. Ids are `<dataset>:<n>:<group>:<language>`."""
    out = []
    for r in records:
        out.append(r)
        if r.split == "train" and r.dataset.endswith("_written"):
            times = group if r.id.split(":")[2] else single
            out += [r.model_copy(update={"id": f"{r.id}:r{i}"}) for i in range(1, times)]
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("data/processed-v3"))
    p.add_argument("--hatecheck", type=Path, default=Path("data/heldout/hatecheck.parquet"))
    p.add_argument("--manifests", type=Path, default=Path("ml/data/manifests-v3"))
    a = p.parse_args(argv)
    import pandas as pd

    held_out = [e.text for e in load_examples()]
    held_out += pd.read_parquet(a.hatecheck)["test_case"].tolist()
    # Own sentences first, so a public duplicate is dropped and not ours.
    files = sorted(a.raw.glob("*.jsonl"), key=lambda f: ("written" not in f.name, f.name))
    records = [r for f in files for r in read_jsonl(f)]
    kept = repeat_written(balance(drop_leaks(records, held_out), CAPS))
    print(f"{len(records)} in, {len(kept)} kept")
    by_file: dict[str, list[Record]] = defaultdict(list)
    for r in kept:
        by_file[r.dataset].append(r)
    for name, recs in by_file.items():
        write_jsonl(a.out / f"{name}.jsonl", recs)
        write_manifest(a.manifests / f"{name}.sha256", recs)
    for key, n in sorted(
        Counter((r.language, r.label) for r in kept if r.split == "train").items()
    ):
        print(*key, n)


if __name__ == "__main__":
    main()
