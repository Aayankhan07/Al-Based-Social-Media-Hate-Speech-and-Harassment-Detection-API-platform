# Phase 1 — Text Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the stub with a real multilingual text detector (English, Urdu, Roman Urdu) served as int8 ONNX with occlusion explanations, backed by our own labelled dataset, a trained language identifier, a developer console, a k6 load test and a free-tier deployment — the first usable product.

**Architecture:** `ml/` is a separate Python package (`moderation_ml`) for data, training, evaluation and export; it writes an artifact directory that `apps/api` loads through `OnnxTextDetector` behind the existing `Detector` interface. The console (`apps/console`, Next.js) talks only to the public API. Nothing in `apps/api` imports PyTorch.

**Tech Stack:** Python 3.12, pandas, scikit-learn, datasets, transformers, torch, optimum[onnxruntime], onnxruntime, joblib, kaggle, google-api-python-client; Next.js 15 App Router, TypeScript, Tailwind, shadcn/ui, Supabase Auth, Vitest, Playwright; k6; Hugging Face Spaces (Docker) + Supabase + Vercel.

## Global Constraints

- Unified record schema (`docs/spec/05-text-detector.md`): `id, dataset, text, language, label, target_groups, rationale_spans, split, source_label`.
- Labels `hate | offensive | harassment | neutral`; languages `en | ur | ur-Latn`.
- Seed `20261205` everywhere; dedupe by normalised text across datasets before splitting.
- Artifact layout `artifacts/text/{model.onnx, tokenizer/, labels.json, targets.json, version.txt, metrics.json}`.
- Version string `text-{backbone}-{YYYY.MM.DD}-{sha4}`.
- Explanations: occlusion, top 10 spans, offsets into the **original** text, skipped when label is neutral.
- Exit targets: macro-F1 ≥ 0.75 en, ≥ 0.70 ur, ≥ 0.65 ur-Latn; langid ≥ 97 %; p95 < 300 ms at 50 req/s; coverage ≥ 85 % on `apps/api`; `ml/tests` run without network or GPU.
- Raw data never committed; only `ml/data/manifests/*.sha256`.
- Tracks run in parallel by different people/agents: A data (Tasks 1–5), B training (6–9), C serving (10–12), D console (13–17), E load + deploy (18–19). Task dependencies are stated per task.

---

## File structure

```
ml/
  pyproject.toml
  moderation_ml/
    __init__.py
    schema.py            Record dataclass, LABELS, LANGS, validate()
    normalize.py         re-export of apps/api normalize for dedupe (import path shim)
    data/
      download.py        per-dataset download functions + CLI
      unify.py           source → Record mappers per dataset
      split.py           dedupe + stratified split + manifest writer
      collect_youtube.py YouTube Data API collector (hashes author ids)
    label/
      guideline.md
      export_for_labelling.py
      import_labels.py
      agreement.py       Cohen's kappa per label
    train/
      baseline_tfidf.py
      finetune_xlmr.py
      langid_train.py
    eval/
      evaluate.py        metrics.json writer (per-language, per-dataset, confusion, latency)
    export/
      to_onnx.py
      quantize.py
      register.py        inserts model_versions row via API DB URL
  tests/
    test_schema.py test_unify.py test_split.py test_agreement.py test_evaluate.py test_langid.py
  data/manifests/        committed hashes
apps/api/moderation_api/
  detectors/text_onnx.py
  detectors/explain.py
  langid.py              (+ charngram loader)
  routers/keys.py        console key management (JWT auth)
  auth_console.py        Supabase JWT verification
apps/console/            Next.js app
infra/k6/text.js
.github/workflows/ci.yml (+ ml and console jobs)
```

---

## Track A — Data

### Task 1: `ml` package, schema, tests

**Files:**
- Create: `ml/pyproject.toml`, `ml/moderation_ml/__init__.py`, `ml/moderation_ml/schema.py`, `ml/tests/__init__.py`, `ml/tests/test_schema.py`
- Modify: `Makefile` (add `ml-install`, `ml-test`), `.github/workflows/ci.yml` (add `ml` job)

**Interfaces:**
- Produces: `Record` (pydantic) with the unified fields; `LABELS`, `LANGS`, `TARGET_GROUPS`; `read_jsonl(path) -> list[Record]`, `write_jsonl(path, records)`.

- [x] **Step 1: `ml/pyproject.toml`**

```toml
[project]
name = "moderation-ml"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
  "pydantic>=2.8", "pandas>=2.2", "scikit-learn>=1.5", "joblib>=1.4",
  "datasets>=2.20", "transformers>=4.44", "torch>=2.3", "accelerate>=0.33",
  "optimum[onnxruntime]>=1.21", "onnxruntime>=1.18", "onnx>=1.16",
  "kaggle>=1.6", "google-api-python-client>=2.140", "tqdm>=4.66",
  "sqlalchemy>=2.0", "psycopg[binary]>=3.2",
]
[project.optional-dependencies]
dev = ["pytest>=8", "ruff>=0.6"]
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"
[tool.setuptools.packages.find]
include = ["moderation_ml*"]
[tool.pytest.ini_options]
testpaths = ["tests"]
[tool.ruff]
line-length = 100
target-version = "py312"
[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]
```

- [x] **Step 2: Failing test** `ml/tests/test_schema.py`

```python
import pytest
from pydantic import ValidationError

from moderation_ml.schema import Record, read_jsonl, write_jsonl


def test_record_roundtrip(tmp_path):
    r = Record(id="davidson:1", dataset="davidson", text="hi", language="en",
               label="neutral", target_groups=[], rationale_spans=[], split="train",
               source_label="2")
    p = tmp_path / "x.jsonl"
    write_jsonl(p, [r])
    assert read_jsonl(p) == [r]


def test_record_rejects_bad_label():
    with pytest.raises(ValidationError):
        Record(id="x", dataset="d", text="t", language="en", label="spam", split="train")
```

- [x] **Step 3: Implement `schema.py`**

```python
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Label = Literal["hate", "offensive", "harassment", "neutral"]
Lang = Literal["en", "ur", "ur-Latn"]
LABELS: tuple[str, ...] = ("hate", "offensive", "harassment", "neutral")
LANGS: tuple[str, ...] = ("en", "ur", "ur-Latn")
TARGET_GROUPS: tuple[str, ...] = (
    "religion", "ethnicity", "nationality", "gender", "sexual_orientation",
    "disability", "caste", "political", "other",
)


class Record(BaseModel):
    id: str
    dataset: str
    text: str = Field(min_length=1)
    language: Lang
    label: Label
    target_groups: list[str] = []
    rationale_spans: list[list[int]] = []
    split: Literal["train", "dev", "test", "unsplit"] = "unsplit"
    source_label: str = ""
    uncertain: bool = False


def read_jsonl(path: Path) -> list[Record]:
    with open(path, encoding="utf-8") as f:
        return [Record.model_validate_json(line) for line in f if line.strip()]


def write_jsonl(path: Path, records: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
```

- [x] **Step 4: Makefile + CI**

Makefile additions:
```makefile
ML=ml
ml-install:
	cd $(ML) && pip install -e ".[dev]"
ml-test:
	cd $(ML) && ruff check . && pytest -q
```
CI job:
```yaml
  ml:
    runs-on: ubuntu-latest
    defaults: { run: { working-directory: ml } }
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12", cache: pip }
      - run: pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
      - run: ruff check . && pytest -q
```

- [x] **Step 5: Run → pass; commit**

```bash
cd ml && pip install -e ".[dev]" && pytest && cd .. && git add -A && git commit -m "feat(ml): package, unified record schema, CI job"
```

---

### Task 2: Dataset download script

**Files:**
- Create: `ml/moderation_ml/data/__init__.py`, `ml/moderation_ml/data/download.py`
- Test: `ml/tests/test_download.py` (argument parsing and skip logic only; no network)

**Interfaces:**
- Produces: `download(dataset: str, out_dir: Path) -> Path` for `davidson | hatexplain | jigsaw | jigsaw_bias | hocurdu | ruold`; CLI `python -m moderation_ml.data.download --all --out data/raw`.

- [x] **Step 1: Failing test**

```python
from pathlib import Path

from moderation_ml.data.download import SOURCES, download


def test_sources_known():
    assert set(SOURCES) == {"davidson", "hatexplain", "jigsaw", "jigsaw_bias", "hocurdu", "ruold"}


def test_download_skips_existing(tmp_path, monkeypatch):
    target = tmp_path / "davidson" / "labeled_data.csv"
    target.parent.mkdir()
    target.write_text("x")
    called = []
    monkeypatch.setitem(SOURCES, "davidson", {"files": ["labeled_data.csv"],
                                              "fetch": lambda d: called.append(d)})
    assert download("davidson", tmp_path) == target.parent
    assert called == []
```

- [x] **Step 2: Implement `download.py`**

```python
import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

DAVIDSON_URL = (
    "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/"
    "master/data/labeled_data.csv"
)


def _http(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)


def _kaggle(competition: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["kaggle", "competitions", "download", "-c", competition, "-p", str(dest)],
                       check=True)
        for z in dest.glob("*.zip"):
            subprocess.run(["python", "-m", "zipfile", "-e", str(z), str(dest)], check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        sys.exit(
            f"Kaggle download failed ({e}). Set KAGGLE_USERNAME/KAGGLE_KEY, accept the "
            f"competition rules at https://www.kaggle.com/c/{competition}, and re-run."
        )


def _hf(name: str, dest: Path) -> None:
    from datasets import load_dataset

    load_dataset(name).save_to_disk(str(dest))


def _manual(note: str):
    def fetch(dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        sys.exit(f"Manual step required for {dest.name}: {note}")

    return fetch


SOURCES: dict[str, dict] = {
    "davidson": {"files": ["labeled_data.csv"],
                 "fetch": lambda d: _http(DAVIDSON_URL, d / "labeled_data.csv")},
    "hatexplain": {"files": ["dataset_dict.json"], "fetch": lambda d: _hf("hatexplain", d)},
    "jigsaw": {"files": ["train.csv"],
               "fetch": lambda d: _kaggle("jigsaw-toxic-comment-classification-challenge", d)},
    "jigsaw_bias": {"files": ["train.csv"],
                    "fetch": lambda d: _kaggle("jigsaw-unintended-bias-in-toxicity-classification", d)},
    "hocurdu": {"files": ["hocurdu.csv"], "fetch": _manual(
        "download the UEF-HOCUrdu CSV from the paper's data link (IEEE Access 2025) and save as "
        "hocurdu.csv with columns text,label")},
    "ruold": {"files": ["ruold.csv"], "fetch": _manual(
        "download RU-OLD from the MDPI Algorithms 2025 supplementary material and save as "
        "ruold.csv with columns text,label")},
}


def download(dataset: str, out_dir: Path) -> Path:
    spec = SOURCES[dataset]
    dest = out_dir / dataset
    if all((dest / f).exists() for f in spec["files"]):
        return dest
    spec["fetch"](dest)
    return dest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--all", action="store_true")
    p.add_argument("datasets", nargs="*")
    a = p.parse_args(argv)
    names = list(SOURCES) if a.all else a.datasets
    for n in names:
        print(n, "->", download(n, a.out))


if __name__ == "__main__":
    main()
```

- [x] **Step 3: Run tests → pass; run the real download once locally** (`python -m moderation_ml.data.download davidson hatexplain --out data/raw`) and confirm files exist. Commit.

```bash
git add -A && git commit -m "feat(ml): dataset download script"
```

---

### Task 3: Unify to the record schema + dedupe/split + manifests

**Files:**
- Create: `ml/moderation_ml/data/unify.py`, `ml/moderation_ml/data/split.py`, `ml/moderation_ml/normalize.py`
- Test: `ml/tests/test_unify.py`, `ml/tests/test_split.py`

**Interfaces:**
- Produces: `unify_davidson(raw_dir) -> list[Record]`, `unify_hatexplain`, `unify_jigsaw`, `unify_hocurdu`, `unify_ruold`, `unify_own`; `UNIFIERS: dict[str, Callable]`; `dedupe_and_split(records, seed=20261205) -> list[Record]`; `write_manifest(path, records) -> str` (sha256 over sorted ids+labels); CLI `python -m moderation_ml.data.split --raw data/raw --out data/processed`.

- [x] **Step 1: Failing tests**

`ml/tests/test_unify.py` (fixtures are tiny hand-written CSV/JSON files under `ml/tests/fixtures/`):
```python
from pathlib import Path

from moderation_ml.data.unify import unify_davidson, unify_jigsaw_row

FIX = Path(__file__).parent / "fixtures"


def test_davidson_mapping():
    recs = unify_davidson(FIX / "davidson")
    labels = {r.id: r.label for r in recs}
    assert labels["davidson:0"] == "hate"       # class 0
    assert labels["davidson:1"] == "offensive"  # class 1
    assert labels["davidson:2"] == "neutral"    # class 2
    assert all(r.language == "en" for r in recs)


def test_jigsaw_mapping():
    assert unify_jigsaw_row({"identity_hate": 1, "threat": 0, "insult": 0, "obscene": 0,
                             "toxic": 1, "severe_toxic": 0}) == "hate"
    assert unify_jigsaw_row({"identity_hate": 0, "threat": 1, "insult": 0, "obscene": 0,
                             "toxic": 1, "severe_toxic": 0}) == "harassment"
    assert unify_jigsaw_row({"identity_hate": 0, "threat": 0, "insult": 0, "obscene": 1,
                             "toxic": 1, "severe_toxic": 0}) == "offensive"
    assert unify_jigsaw_row({k: 0 for k in
                             ["identity_hate", "threat", "insult", "obscene", "toxic",
                              "severe_toxic"]}) == "neutral"
```

Fixture `ml/tests/fixtures/davidson/labeled_data.csv`:
```
,count,hate_speech,offensive_language,neither,class,tweet
0,3,3,0,0,0,"group slur text"
1,3,0,3,0,1,"you idiot"
2,3,0,0,3,2,"nice day"
```

`ml/tests/test_split.py`:
```python
from moderation_ml.data.split import dedupe_and_split
from moderation_ml.schema import Record


def _r(i, text, label="neutral", split="unsplit"):
    return Record(id=f"d:{i}", dataset="d", text=text, language="en", label=label, split=split)


def test_dedupe_keeps_first_and_splits_stratified():
    recs = [_r(i, f"text {i % 50}", label="hate" if i % 2 else "neutral") for i in range(200)]
    out = dedupe_and_split(recs)
    assert len(out) == 50                      # 150 duplicates dropped
    splits = {s: sum(1 for r in out if r.split == s) for s in ("train", "dev", "test")}
    assert splits["train"] >= 35 and splits["dev"] >= 4 and splits["test"] >= 4


def test_source_split_preserved():
    recs = [_r(1, "a", split="test"), _r(2, "b", split="train")]
    assert {r.split for r in dedupe_and_split(recs)} == {"test", "train"}
```

- [x] **Step 2: Implement**

`ml/moderation_ml/normalize.py` (minimal dedupe key; the API's full normaliser is Phase 2):
```python
import re
import unicodedata


def dedupe_key(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"https?://\S+|@\w+", " ", t)
    return re.sub(r"\s+", " ", t).strip()
```

`ml/moderation_ml/data/unify.py`:
```python
import csv
import json
from collections.abc import Callable
from pathlib import Path

from moderation_ml.schema import Record

_DAVIDSON = {"0": "hate", "1": "offensive", "2": "neutral"}


def unify_davidson(raw: Path) -> list[Record]:
    out = []
    with open(raw / "labeled_data.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(Record(id=f"davidson:{row['']}", dataset="davidson", text=row["tweet"],
                              language="en", label=_DAVIDSON[row["class"]],
                              source_label=row["class"]))
    return out


def unify_jigsaw_row(row: dict) -> str:
    if int(row["identity_hate"]):
        return "hate"
    if int(row["threat"]) or int(row["insult"]):
        return "harassment"
    if int(row["obscene"]) or int(row["toxic"]) or int(row["severe_toxic"]):
        return "offensive"
    return "neutral"


def unify_jigsaw(raw: Path) -> list[Record]:
    out = []
    with open(raw / "train.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(Record(id=f"jigsaw:{row['id']}", dataset="jigsaw",
                              text=row["comment_text"], language="en",
                              label=unify_jigsaw_row(row), source_label=""))
    return out


_HX = {"hatespeech": "hate", "offensive": "offensive", "normal": "neutral"}
_HX_TARGET = {
    "Religion": "religion", "Islam": "religion", "Christian": "religion", "Jewish": "religion",
    "Hindu": "religion", "African": "ethnicity", "Arab": "ethnicity", "Asian": "ethnicity",
    "Caucasian": "ethnicity", "Hispanic": "ethnicity", "Refugee": "nationality",
    "Women": "gender", "Men": "gender", "Homosexual": "sexual_orientation",
    "Disability": "disability", "Economic": "other", "Other": "other",
}


def unify_hatexplain(raw: Path) -> list[Record]:
    from datasets import load_from_disk

    ds = load_from_disk(str(raw))
    out = []
    for split in ("train", "validation", "test"):
        for ex in ds[split]:
            labels = ex["annotators"]["label"]
            maj = max(set(labels), key=labels.count)
            label = _HX[["hatespeech", "normal", "offensive"][maj]]
            tokens = ex["post_tokens"]
            text = " ".join(tokens)
            spans = []
            if ex["rationales"]:
                flags = [any(r[i] for r in ex["rationales"] if i < len(r))
                         for i in range(len(tokens))]
                pos = 0
                for tok, fl in zip(tokens, flags, strict=False):
                    if fl:
                        spans.append([pos, pos + len(tok)])
                    pos += len(tok) + 1
            targets = sorted({_HX_TARGET.get(t, "other")
                              for ts in ex["annotators"]["target"] for t in ts if t != "None"})
            out.append(Record(id=f"hatexplain:{ex['id']}", dataset="hatexplain", text=text,
                              language="en", label=label, target_groups=targets,
                              rationale_spans=spans,
                              split="dev" if split == "validation" else split))
    return out


def _simple_csv(raw: Path, name: str, lang: str, mapping: dict[str, str]) -> list[Record]:
    out = []
    with open(raw / f"{name}.csv", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            out.append(Record(id=f"{name}:{i}", dataset=name, text=row["text"], language=lang,
                              label=mapping[row["label"].strip().lower()],
                              source_label=row["label"]))
    return out


def unify_hocurdu(raw: Path) -> list[Record]:
    return _simple_csv(raw, "hocurdu", "ur",
                       {"hate": "hate", "offensive": "offensive", "neither": "neutral"})


def unify_ruold(raw: Path) -> list[Record]:
    return _simple_csv(raw, "ruold", "ur-Latn",
                       {"offensive": "offensive", "not offensive": "neutral", "not": "neutral",
                        "1": "offensive", "0": "neutral"})


def unify_own(raw: Path) -> list[Record]:
    with open(raw / "own.jsonl", encoding="utf-8") as f:
        return [Record.model_validate_json(line) for line in f if line.strip()]


UNIFIERS: dict[str, Callable[[Path], list[Record]]] = {
    "davidson": unify_davidson, "hatexplain": unify_hatexplain, "jigsaw": unify_jigsaw,
    "hocurdu": unify_hocurdu, "ruold": unify_ruold, "own": unify_own,
}
```

`ml/moderation_ml/data/split.py`:
```python
import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path

from moderation_ml.data.unify import UNIFIERS
from moderation_ml.normalize import dedupe_key
from moderation_ml.schema import Record, write_jsonl

SEED = 20261205


def dedupe_and_split(records: list[Record], seed: int = SEED,
                     ratios=(0.8, 0.1, 0.1)) -> list[Record]:
    seen: set[str] = set()
    kept: list[Record] = []
    for r in records:
        k = dedupe_key(r.text)
        if k in seen:
            continue
        seen.add(k)
        kept.append(r)
    rng = random.Random(seed)
    by_label: dict[str, list[Record]] = defaultdict(list)
    for r in kept:
        if r.split == "unsplit":
            by_label[r.label].append(r)
    for recs in by_label.values():
        rng.shuffle(recs)
        n = len(recs)
        n_train = int(n * ratios[0])
        n_dev = int(n * ratios[1])
        for i, r in enumerate(recs):
            r.split = "train" if i < n_train else "dev" if i < n_train + n_dev else "test"
    return kept


def write_manifest(path: Path, records: list[Record]) -> str:
    h = hashlib.sha256()
    for r in sorted(records, key=lambda r: r.id):
        h.update(f"{r.id}\t{r.label}\t{r.split}\n".encode())
    digest = h.hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{digest}  n={len(records)}\n")
    return digest


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--manifests", type=Path, default=Path("ml/data/manifests"))
    p.add_argument("datasets", nargs="*", default=list(UNIFIERS))
    a = p.parse_args(argv)
    for name in a.datasets:
        raw = a.raw / name
        if not raw.exists():
            print(f"skip {name}: {raw} missing")
            continue
        recs = dedupe_and_split(UNIFIERS[name](raw))
        write_jsonl(a.out / f"{name}.jsonl", recs)
        print(name, len(recs), write_manifest(a.manifests / f"{name}.sha256", recs))


if __name__ == "__main__":
    main()
```

- [x] **Step 3: Run tests → pass; run for real on downloaded sets; commit manifests only**

```bash
cd ml && pytest && python -m moderation_ml.data.split --raw ../data/raw --out ../data/processed --manifests data/manifests davidson hatexplain
git add -A && git commit -m "feat(ml): unify datasets, dedupe, stratified split, manifests"
```

---

### Task 4: YouTube collector (own data candidates)

**Files:**
- Create: `ml/moderation_ml/data/collect_youtube.py`, `ml/moderation_ml/data/lexicons/seed_terms.txt`
- Test: `ml/tests/test_collect.py` (hashing and over-sampling logic; API mocked)

**Interfaces:**
- Produces: `hash_author(author_id, salt) -> str`; `select_candidates(comments, seed_terms, target_n, slur_share=0.5, seed=SEED) -> list[dict]`; CLI `python -m moderation_ml.data.collect_youtube --channels channels.txt --n 3000 --out data/raw/own/candidates.jsonl` (needs `YOUTUBE_API_KEY`, `AUTHOR_SALT`).

- [x] **Step 1: Failing tests**

```python
from moderation_ml.data.collect_youtube import hash_author, select_candidates


def test_hash_author_salted():
    assert hash_author("u1", "s1") != hash_author("u1", "s2")
    assert len(hash_author("u1", "s1")) == 64


def test_select_candidates_oversamples_lexicon_hits():
    comments = [{"text": f"plain {i}"} for i in range(100)] + \
               [{"text": f"kafir {i}"} for i in range(20)]
    out = select_candidates(comments, {"kafir"}, target_n=40, slur_share=0.5)
    hits = sum(1 for c in out if "kafir" in c["text"])
    assert len(out) == 40 and hits == 20
```

- [x] **Step 2: Implement**

`seed_terms.txt`: one Roman Urdu / Urdu / English slur or insult term per line (team fills from the labelling guideline; start with ≥ 40 terms; file is committed because it holds lexicon terms, not user content).

`collect_youtube.py`:
```python
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

SEED = 20261205


def hash_author(author_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{author_id}".encode()).hexdigest()


def select_candidates(comments: list[dict], seed_terms: set[str], target_n: int,
                      slur_share: float = 0.5, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    hits = [c for c in comments if any(t in c["text"].lower() for t in seed_terms)]
    rest = [c for c in comments if c not in hits]
    rng.shuffle(hits)
    rng.shuffle(rest)
    n_hits = min(len(hits), int(target_n * slur_share))
    return hits[:n_hits] + rest[: target_n - n_hits]


def fetch_comments(api_key: str, channel_ids: list[str], per_channel: int) -> list[dict]:
    from googleapiclient.discovery import build

    yt = build("youtube", "v3", developerKey=api_key)
    out = []
    for ch in channel_ids:
        vids = yt.search().list(part="id", channelId=ch, maxResults=10, order="date",
                                type="video").execute()
        for item in vids.get("items", []):
            vid = item["id"]["videoId"]
            req = yt.commentThreads().list(part="snippet", videoId=vid, maxResults=100,
                                           textFormat="plainText")
            while req and len(out) < per_channel * len(channel_ids):
                res = req.execute()
                for t in res.get("items", []):
                    s = t["snippet"]["topLevelComment"]["snippet"]
                    out.append({"text": s["textDisplay"], "video_id": vid,
                                "author_id": s.get("authorChannelId", {}).get("value", "")})
                req = yt.commentThreads().list_next(req, res)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--channels", type=Path, required=True)
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--out", type=Path, default=Path("data/raw/own/candidates.jsonl"))
    a = p.parse_args(argv)
    api_key, salt = os.environ["YOUTUBE_API_KEY"], os.environ["AUTHOR_SALT"]
    terms = {t.strip().lower() for t in
             (Path(__file__).parent / "lexicons" / "seed_terms.txt").read_text("utf-8").splitlines()
             if t.strip()}
    channels = [c.strip() for c in a.channels.read_text().splitlines() if c.strip()]
    raw = fetch_comments(api_key, channels, per_channel=a.n)
    chosen = select_candidates(raw, terms, a.n)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for i, c in enumerate(chosen):
            f.write(json.dumps({"id": f"own:{i}", "text": c["text"], "video_id": c["video_id"],
                                "author_hash": hash_author(c["author_id"], salt)},
                               ensure_ascii=False) + "\n")
    print(len(chosen), "candidates ->", a.out)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run tests → pass; commit. Run the collector only after ethics approval is recorded in `docs/ethics-approval.md`.** <!-- Phase 1 run: code and tests done; collector not run (needs ethics approval, YOUTUBE_API_KEY, AUTHOR_SALT, seed terms) -->

---

### Task 5: Annotation guideline, labelling export/import, agreement

**Files:**
- Create: `ml/moderation_ml/label/guideline.md`, `ml/moderation_ml/label/export_for_labelling.py`, `ml/moderation_ml/label/import_labels.py`, `ml/moderation_ml/label/agreement.py`
- Test: `ml/tests/test_agreement.py`, `ml/tests/test_import_labels.py`

**Interfaces:**
- Produces: `cohen_kappa(a: list[str], b: list[str]) -> float`; `per_label_kappa(a, b, labels) -> dict[str, float]`; `merge_annotations(rows_a, rows_b, rows_adjudicated) -> list[Record]` (language chosen by annotator A, disagreements resolved by adjudicated row, else dropped); CSV export columns `id,text,language,label,target_groups,uncertain,note`.

- [x] **Step 1: Write `guideline.md`** with: purpose; the four labels with 5 examples each in en, ur-Latn, ur; the nine target groups with examples; edge cases (sarcasm, quoting someone else's hate, reclaimed slurs, criticism of a religion vs hate against its followers, political insults vs ethnic hate, threats); the rule "when unsure choose the less severe label and tick `uncertain`"; language choice rules (script-based; mixed → majority of tokens); annotator wellbeing note (breaks every 45 minutes, opt-out).

- [x] **Step 2: Failing tests**

`test_agreement.py`:
```python
from moderation_ml.label.agreement import cohen_kappa, per_label_kappa


def test_kappa_perfect_and_chance():
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    assert abs(cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])) < 1e-9


def test_per_label():
    k = per_label_kappa(["hate", "neutral", "hate"], ["hate", "neutral", "neutral"],
                        ["hate", "neutral"])
    assert set(k) == {"hate", "neutral"} and 0 <= k["hate"] <= 1
```

`test_import_labels.py`:
```python
from moderation_ml.label.import_labels import merge_annotations

A = [{"id": "own:1", "text": "t1", "language": "ur-Latn", "label": "hate",
      "target_groups": "religion", "uncertain": "0"},
     {"id": "own:2", "text": "t2", "language": "en", "label": "neutral", "target_groups": "",
      "uncertain": "0"}]
B = [{"id": "own:1", "text": "t1", "language": "ur-Latn", "label": "hate",
      "target_groups": "religion", "uncertain": "0"},
     {"id": "own:2", "text": "t2", "language": "en", "label": "offensive", "target_groups": "",
      "uncertain": "0"}]
ADJ = [{"id": "own:2", "label": "offensive", "target_groups": ""}]


def test_merge_uses_adjudication_on_disagreement():
    recs = {r.id: r for r in merge_annotations(A, B, ADJ)}
    assert recs["own:1"].label == "hate" and recs["own:1"].target_groups == ["religion"]
    assert recs["own:2"].label == "offensive"


def test_merge_drops_unresolved():
    assert [r.id for r in merge_annotations(A, B, [])] == ["own:1"]
```

- [x] **Step 3: Implement**

`agreement.py`:
```python
from collections import Counter


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def per_label_kappa(a: list[str], b: list[str], labels: list[str]) -> dict[str, float]:
    return {
        lbl: cohen_kappa([x == lbl for x in a], [y == lbl for y in b])  # type: ignore[list-item]
        for lbl in labels
    }
```

`export_for_labelling.py`: reads `candidates.jsonl`, writes `data/raw/own/to_label_{A,B}.csv` with columns `id,text,language,label,target_groups,uncertain,note` (language pre-filled by the API heuristic, label blank), identical content for both annotators.

`import_labels.py`:
```python
import argparse
import csv
from pathlib import Path

from moderation_ml.schema import Record, write_jsonl


def merge_annotations(rows_a: list[dict], rows_b: list[dict],
                      adjudicated: list[dict]) -> list[Record]:
    b = {r["id"]: r for r in rows_b}
    adj = {r["id"]: r for r in adjudicated}
    out = []
    for ra in rows_a:
        rb = b.get(ra["id"])
        if rb is None:
            continue
        if ra["label"] == rb["label"]:
            label, targets = ra["label"], ra["target_groups"]
        elif ra["id"] in adj:
            label, targets = adj[ra["id"]]["label"], adj[ra["id"]]["target_groups"]
        else:
            continue
        out.append(Record(id=ra["id"], dataset="own", text=ra["text"], language=ra["language"],
                          label=label,
                          target_groups=[t for t in targets.split("|") if t],
                          uncertain=ra.get("uncertain", "0") == "1"))
    return out


def _read(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--adjudicated", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/raw/own/own.jsonl"))
    a = p.parse_args(argv)
    adj = _read(a.adjudicated) if a.adjudicated else []
    recs = merge_annotations(_read(a.a), _read(a.b), adj)
    write_jsonl(a.out, recs)
    print(len(recs), "records ->", a.out)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests → pass; commit. Labelling itself is a human task: export → two annotators → `agreement.py` report (κ ≥ 0.70 per label or revise the guideline and relabel a 100-item pilot) → adjudicate → import → `split.py own` → commit `ml/data/manifests/own.sha256`.** <!-- Phase 1 run: code and tests done; labelling not started (needs annotators) -->

---
## Track B — Training, evaluation, export

### Task 6: Evaluation harness (before any model)

**Files:**
- Create: `ml/moderation_ml/eval/__init__.py`, `ml/moderation_ml/eval/evaluate.py`
- Test: `ml/tests/test_evaluate.py`

**Interfaces:**
- Produces: `compute_metrics(records: list[Record], preds: list[str], latencies_ms: list[float] | None = None) -> dict` matching the `metrics.json` schema in `docs/spec/05-text-detector.md`; `Predictor` protocol `predict_texts(texts: list[str]) -> list[str]`; CLI `python -m moderation_ml.eval.evaluate --predictor {tfidf,onnx} --artifact <dir> --data data/processed --split test --out <dir>/metrics.json`.

- [x] **Step 1: Failing test**

```python
from moderation_ml.eval.evaluate import compute_metrics
from moderation_ml.schema import Record


def _r(i, lang, label):
    return Record(id=f"d:{i}", dataset="d", text=f"t{i}", language=lang, label=label, split="test")


def test_compute_metrics_shape():
    recs = [_r(0, "en", "hate"), _r(1, "en", "neutral"), _r(2, "ur", "offensive"),
            _r(3, "ur-Latn", "harassment")]
    preds = ["hate", "neutral", "neutral", "harassment"]
    m = compute_metrics(recs, preds, latencies_ms=[10, 12, 9, 11])
    assert set(m) >= {"overall", "per_language", "per_dataset", "confusion", "latency_cpu_ms"}
    assert m["overall"]["accuracy"] == 0.75
    assert m["per_language"]["en"]["macro_f1"] == 1.0
    assert len(m["confusion"]) == 4 and sum(map(sum, m["confusion"])) == 4
    assert m["latency_cpu_ms"]["p95"] >= m["latency_cpu_ms"]["p50"]
```

- [x] **Step 2: Implement `evaluate.py`**

```python
import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Protocol

from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from moderation_ml.schema import LABELS, Record, read_jsonl


class Predictor(Protocol):
    def predict_texts(self, texts: list[str]) -> list[str]: ...


def _block(y, p) -> dict:
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=list(LABELS), zero_division=0)
    return {
        "macro_f1": float(f1_score(y, p, labels=list(LABELS), average="macro", zero_division=0)),
        "accuracy": float(sum(a == b for a, b in zip(y, p, strict=True)) / len(y)),
        "per_class": {lbl: {"p": float(pr[i]), "r": float(rc[i]), "f1": float(f1[i])}
                      for i, lbl in enumerate(LABELS)},
        "n": len(y),
    }


def compute_metrics(records: list[Record], preds: list[str],
                    latencies_ms: list[float] | None = None) -> dict:
    y = [r.label for r in records]
    out = {"overall": _block(y, preds), "per_language": {}, "per_dataset": {}}
    by_lang, by_ds = defaultdict(list), defaultdict(list)
    for r, p in zip(records, preds, strict=True):
        by_lang[r.language].append((r.label, p))
        by_ds[r.dataset].append((r.label, p))
    for k, pairs in by_lang.items():
        out["per_language"][k] = _block([a for a, _ in pairs], [b for _, b in pairs])
    for k, pairs in by_ds.items():
        out["per_dataset"][k] = _block([a for a, _ in pairs], [b for _, b in pairs])
    out["confusion"] = confusion_matrix(y, preds, labels=list(LABELS)).tolist()
    if latencies_ms:
        s = sorted(latencies_ms)
        out["latency_cpu_ms"] = {
            "p50": float(statistics.median(s)),
            "p95": float(s[min(len(s) - 1, int(0.95 * len(s)))]),
        }
    return out


def load_predictor(kind: str, artifact: Path) -> Predictor:
    if kind == "tfidf":
        from moderation_ml.train.baseline_tfidf import TfidfPredictor

        return TfidfPredictor.load(artifact)
    if kind == "onnx":
        from moderation_ml.export.onnx_predictor import OnnxPredictor

        return OnnxPredictor(artifact)
    raise ValueError(kind)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictor", choices=["tfidf", "onnx"], required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    recs = [r for f in sorted(a.data.glob("*.jsonl")) for r in read_jsonl(f) if r.split == a.split]
    pred = load_predictor(a.predictor, a.artifact)
    preds, lat = [], []
    for r in recs:
        t0 = time.perf_counter()
        preds.append(pred.predict_texts([r.text])[0])
        lat.append((time.perf_counter() - t0) * 1000)
    m = compute_metrics(recs, preds, lat)
    version_file = a.artifact / "version.txt"
    m["version"] = version_file.read_text().strip() if version_file.exists() else a.artifact.name
    out = a.out or a.artifact / "metrics.json"
    out.write_text(json.dumps(m, indent=2))
    print(json.dumps({k: m["per_language"][k]["macro_f1"] for k in m["per_language"]}, indent=2))


if __name__ == "__main__":
    main()
```

- [x] **Step 3: Run → pass; commit** `git commit -m "feat(ml): evaluation harness writing metrics.json"`

---

### Task 7: TF-IDF baseline

**Files:**
- Create: `ml/moderation_ml/train/__init__.py`, `ml/moderation_ml/train/baseline_tfidf.py`
- Test: `ml/tests/test_baseline.py`

**Interfaces:**
- Produces: `TfidfPredictor` with `fit(texts, labels)`, `predict_texts(texts)`, `save(dir)`, `load(dir)`; CLI `python -m moderation_ml.train.baseline_tfidf --data data/processed --out ml/artifacts/baseline`.

- [x] **Step 1: Failing test**

```python
from moderation_ml.train.baseline_tfidf import TfidfPredictor


def test_baseline_fits_and_roundtrips(tmp_path):
    texts = ["i hate those people", "nice day", "you idiot", "lovely"] * 5
    labels = ["hate", "neutral", "offensive", "neutral"] * 5
    m = TfidfPredictor().fit(texts, labels)
    assert m.predict_texts(["you idiot"]) == ["offensive"]
    m.save(tmp_path)
    assert TfidfPredictor.load(tmp_path).predict_texts(["nice day"]) == ["neutral"]
```

- [x] **Step 2: Implement**

```python
import argparse
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from moderation_ml.schema import read_jsonl


class TfidfPredictor:
    def __init__(self) -> None:
        self.pipe = Pipeline([
            ("feats", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                         sublinear_tf=True)),
            ])),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)),
        ])

    def fit(self, texts: list[str], labels: list[str]) -> "TfidfPredictor":
        self.pipe.fit(texts, labels)
        return self

    def predict_texts(self, texts: list[str]) -> list[str]:
        return [str(x) for x in self.pipe.predict(texts)]

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipe, d / "model.joblib")
        (d / "version.txt").write_text("text-tfidf-baseline")

    @classmethod
    def load(cls, d: Path) -> "TfidfPredictor":
        m = cls()
        m.pipe = joblib.load(d / "model.joblib")
        return m


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("ml/artifacts/baseline"))
    a = p.parse_args(argv)
    recs = [r for f in sorted(a.data.glob("*.jsonl")) for r in read_jsonl(f) if r.split == "train"]
    TfidfPredictor().fit([r.text for r in recs], [r.label for r in recs]).save(a.out)
    print("saved", a.out, "n_train", len(recs))


if __name__ == "__main__":
    main()
```

- [x] **Step 3: Run tests → pass; train on real data; evaluate; commit code + `ml/artifacts/baseline/metrics.json`? No — artifacts are ignored. Commit code only and paste the per-language macro-F1 into `docs/phase-reports/phase1.md` (create the file with a "Baseline" section).**

```bash
python -m moderation_ml.train.baseline_tfidf --data ../data/processed --out artifacts/baseline
python -m moderation_ml.eval.evaluate --predictor tfidf --artifact artifacts/baseline --data ../data/processed
git add -A && git commit -m "feat(ml): TF-IDF + logistic regression baseline"
```

---

### Task 8: XLM-R fine-tuning script (runs on Colab/Kaggle T4)

**Files:**
- Create: `ml/moderation_ml/train/finetune_xlmr.py`, `ml/notebooks/train_colab.md` (copy-paste cell list)
- Test: `ml/tests/test_finetune_smoke.py` (tiny model, 8 examples, 1 step, CPU)

**Interfaces:**
- Produces: HF model directory `ml/artifacts/text-hf/<run>/` with `config.json`, weights, tokenizer, `labels.json`, `targets.json`, `train_args.json`; a two-head model class `TextClassifier(backbone, n_labels=4, n_targets=9)`; `build_dataset(records, tokenizer, max_len=256)`; `train(args) -> Path`.

- [x] **Step 1: Failing smoke test**

```python
from pathlib import Path

from moderation_ml.schema import Record
from moderation_ml.train.finetune_xlmr import TrainArgs, train


def test_train_smoke(tmp_path: Path):
    recs = [Record(id=f"d:{i}", dataset="d", text=f"example {i}", language="en",
                   label=["hate", "offensive", "harassment", "neutral"][i % 4],
                   target_groups=["other"] if i % 4 == 0 else [], split="train" if i < 6 else "dev")
            for i in range(8)]
    out = train(TrainArgs(backbone="hf-internal-testing/tiny-random-xlm-roberta",
                          records=recs, out_dir=tmp_path, epochs=1, batch_size=4,
                          max_len=32, lr=1e-4, device="cpu"))
    assert (out / "labels.json").exists() and (out / "config.json").exists()
```

- [x] **Step 2: Implement `finetune_xlmr.py`**

```python
import argparse
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from moderation_ml.schema import LABELS, TARGET_GROUPS, Record, read_jsonl

SEED = 20261205


@dataclass
class TrainArgs:
    backbone: str = "xlm-roberta-base"
    records: list[Record] = field(default_factory=list)
    out_dir: Path = Path("ml/artifacts/text-hf/run")
    epochs: int = 3
    batch_size: int = 32
    max_len: int = 256
    lr: float = 2e-5
    target_loss_weight: float = 0.5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    patience: int = 1


class TextClassifier(nn.Module):
    def __init__(self, backbone: str, n_labels: int = 4, n_targets: int = 9) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.label_head = nn.Linear(h, n_labels)
        self.target_head = nn.Linear(h, n_targets)

    def forward(self, input_ids, attention_mask):
        x = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        x = self.drop(x)
        return self.label_head(x), self.target_head(x)


class RecDataset(Dataset):
    def __init__(self, recs: list[Record], tok, max_len: int) -> None:
        self.recs, self.tok, self.max_len = recs, tok, max_len

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        enc = self.tok(r.text, truncation=True, max_length=self.max_len)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": LABELS.index(r.label),
            "targets": [1.0 if t in r.target_groups else 0.0 for t in TARGET_GROUPS],
            "has_targets": 1.0 if r.dataset in ("hatexplain", "own", "review") else 0.0,
        }


def collate(tok):
    def _c(batch):
        enc = tok.pad({"input_ids": [b["input_ids"] for b in batch],
                       "attention_mask": [b["attention_mask"] for b in batch]},
                      return_tensors="pt")
        enc["label"] = torch.tensor([b["label"] for b in batch])
        enc["targets"] = torch.tensor([b["targets"] for b in batch])
        enc["has_targets"] = torch.tensor([b["has_targets"] for b in batch])
        return enc

    return _c


def class_weights(recs: list[Record]) -> torch.Tensor:
    counts = torch.tensor([sum(1 for r in recs if r.label == lbl) for lbl in LABELS], dtype=torch.float)
    w = 1.0 / torch.sqrt(counts.clamp(min=1))
    return w / w.mean()


@torch.no_grad()
def evaluate_macro_f1(model, loader, device) -> float:
    from sklearn.metrics import f1_score

    model.eval()
    ys, ps = [], []
    for b in loader:
        logits, _ = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        ps += logits.argmax(-1).cpu().tolist()
        ys += b["label"].tolist()
    return float(f1_score(ys, ps, average="macro", labels=list(range(4)), zero_division=0))


def train(a: TrainArgs) -> Path:
    random.seed(SEED)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(a.backbone)
    model = TextClassifier(a.backbone).to(a.device)
    tr = [r for r in a.records if r.split == "train"]
    dv = [r for r in a.records if r.split == "dev"]
    tl = DataLoader(RecDataset(tr, tok, a.max_len), batch_size=a.batch_size, shuffle=True,
                    collate_fn=collate(tok))
    dl = DataLoader(RecDataset(dv, tok, a.max_len), batch_size=a.batch_size, collate_fn=collate(tok))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = max(1, a.epochs * math.ceil(len(tr) / a.batch_size))
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    ce = nn.CrossEntropyLoss(weight=class_weights(tr).to(a.device))
    bce = nn.BCEWithLogitsLoss(reduction="none")
    best, bad = -1.0, 0
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(a.epochs):
        model.train()
        for b in tl:
            logits, tlogits = model(b["input_ids"].to(a.device), b["attention_mask"].to(a.device))
            loss = ce(logits, b["label"].to(a.device))
            tloss = bce(tlogits, b["targets"].to(a.device)).mean(-1)
            loss = loss + a.target_loss_weight * (tloss * b["has_targets"].to(a.device)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        f1 = evaluate_macro_f1(model, dl, a.device) if dv else 0.0
        print(f"epoch {epoch} dev macro-F1 {f1:.4f}")
        if f1 > best:
            best, bad = f1, 0
            model.encoder.save_pretrained(a.out_dir)
            tok.save_pretrained(a.out_dir)
            torch.save({"label_head": model.label_head.state_dict(),
                        "target_head": model.target_head.state_dict()}, a.out_dir / "heads.pt")
        else:
            bad += 1
            if bad > a.patience:
                break
    (a.out_dir / "labels.json").write_text(json.dumps(list(LABELS)))
    (a.out_dir / "targets.json").write_text(json.dumps(list(TARGET_GROUPS)))
    (a.out_dir / "train_args.json").write_text(json.dumps(
        {k: str(v) for k, v in a.__dict__.items() if k != "records"} | {"best_dev_macro_f1": best}))
    return a.out_dir


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="xlm-roberta-base")
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("ml/artifacts/text-hf/run"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    x = p.parse_args(argv)
    recs = [r for f in sorted(x.data.glob("*.jsonl")) for r in read_jsonl(f)]
    train(TrainArgs(backbone=x.backbone, records=recs, out_dir=x.out, epochs=x.epochs,
                    batch_size=x.batch_size, max_len=x.max_len, lr=x.lr))


if __name__ == "__main__":
    main()
```

`ml/notebooks/train_colab.md`: cells — `!git clone <repo>`; `!pip install -e ml --extra-index-url https://download.pytorch.org/whl/cu121`; upload `data/processed/*.jsonl` (or `!kaggle`/HF download); `!python -m moderation_ml.train.finetune_xlmr --data data/processed --out ml/artifacts/text-hf/xlmr`; `!python -m moderation_ml.export.to_onnx --hf ml/artifacts/text-hf/xlmr --out artifacts/text`; zip and download `artifacts/text`.

- [ ] **Step 3: Run smoke test → pass (CPU, < 1 min); commit; run the real training on Colab; record dev F1 per backbone in `docs/phase-reports/phase1.md`.** <!-- Phase 1 run: trained on Kaggle T4, text-xlmr-2026.12.09-09a2 -->

---

### Task 9: ONNX export, quantisation, ONNX predictor, registration

**Files:**
- Create: `ml/moderation_ml/export/__init__.py`, `ml/moderation_ml/export/to_onnx.py`, `ml/moderation_ml/export/quantize.py`, `ml/moderation_ml/export/onnx_predictor.py`, `ml/moderation_ml/export/register.py`
- Test: `ml/tests/test_export_smoke.py` (tiny model end to end on CPU)

**Interfaces:**
- Produces: `export(hf_dir, out_dir) -> Path` writing `model.onnx` (inputs `input_ids`, `attention_mask`; outputs `label_logits [B,4]`, `target_logits [B,9]`), `tokenizer/`, `labels.json`, `targets.json`, `version.txt`; `quantize(out_dir) -> Path` writing int8 `model.onnx` in place and `model.fp32.onnx` beside it; `OnnxPredictor(dir)` with `predict_texts` and `predict_proba(texts) -> list[dict[str,float]]`; `make_version(backbone, metrics_path, manifests_dir) -> str`; `register.py` CLI inserting a `model_versions` row with status `candidate` via `DATABASE_URL`.

- [x] **Step 1: Failing smoke test**

```python
import json
from pathlib import Path

from moderation_ml.export.onnx_predictor import OnnxPredictor
from moderation_ml.export.quantize import quantize
from moderation_ml.export.to_onnx import export
from moderation_ml.schema import Record
from moderation_ml.train.finetune_xlmr import TrainArgs, train


def test_export_quantize_predict(tmp_path: Path):
    recs = [Record(id=f"d:{i}", dataset="d", text=f"example {i}", language="en",
                   label=["hate", "offensive", "harassment", "neutral"][i % 4],
                   split="train" if i < 6 else "dev") for i in range(8)]
    hf = train(TrainArgs(backbone="hf-internal-testing/tiny-random-xlm-roberta", records=recs,
                         out_dir=tmp_path / "hf", epochs=1, batch_size=4, max_len=32, device="cpu"))
    out = export(hf, tmp_path / "onnx", version="text-tiny-2026.12.05-0000")
    quantize(out)
    assert (out / "model.onnx").exists() and (out / "model.fp32.onnx").exists()
    pred = OnnxPredictor(out)
    probs = pred.predict_proba(["hello", "world"])
    assert len(probs) == 2 and abs(sum(probs[0].values()) - 1) < 1e-4
    assert json.loads((out / "labels.json").read_text()) == ["hate", "offensive", "harassment", "neutral"]
```

- [x] **Step 2: Implement**

`to_onnx.py`:
```python
import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer

from moderation_ml.train.finetune_xlmr import TextClassifier


def export(hf_dir: Path, out_dir: Path, version: str, opset: int = 17) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(hf_dir)
    model = TextClassifier(str(hf_dir))
    heads = torch.load(hf_dir / "heads.pt", map_location="cpu")
    model.label_head.load_state_dict(heads["label_head"])
    model.target_head.load_state_dict(heads["target_head"])
    model.eval()
    enc = tok(["export sample"], return_tensors="pt", padding=True)
    torch.onnx.export(
        model, (enc["input_ids"], enc["attention_mask"]), out_dir / "model.onnx",
        input_names=["input_ids", "attention_mask"],
        output_names=["label_logits", "target_logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "label_logits": {0: "batch"}, "target_logits": {0: "batch"}},
        opset_version=opset,
    )
    tok.save_pretrained(out_dir / "tokenizer")
    for f in ("labels.json", "targets.json"):
        shutil.copy(hf_dir / f, out_dir / f)
    (out_dir / "version.txt").write_text(version)
    return out_dir


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("artifacts/text"))
    p.add_argument("--version", required=True)
    a = p.parse_args(argv)
    print(export(a.hf, a.out, a.version))


if __name__ == "__main__":
    main()
```

`quantize.py`:
```python
import argparse
import shutil
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def quantize(out_dir: Path) -> Path:
    src = out_dir / "model.onnx"
    fp32 = out_dir / "model.fp32.onnx"
    shutil.move(src, fp32)
    quantize_dynamic(str(fp32), str(src), weight_type=QuantType.QInt8)
    return src


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    print(quantize(p.parse_args().dir))
```

`onnx_predictor.py`:
```python
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class OnnxPredictor:
    def __init__(self, d: Path, threads: int = 2, max_len: int = 256,
                 model_file: str = "model.onnx") -> None:
        self.labels = json.loads((d / "labels.json").read_text())
        self.tok = AutoTokenizer.from_pretrained(d / "tokenizer")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(d / model_file), so, providers=["CPUExecutionProvider"])
        self.max_len = max_len

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="np")
        logits, _ = self.sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64),
                                         "attention_mask": enc["attention_mask"].astype(np.int64)})
        return [dict(zip(self.labels, map(float, row), strict=True)) for row in _softmax(logits)]

    def predict_texts(self, texts: list[str]) -> list[str]:
        return [max(p, key=p.get) for p in self.predict_proba(texts)]
```

`register.py`:
```python
import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine, text


def make_version(backbone: str, metrics_path: Path, manifests_dir: Path) -> str:
    h = hashlib.sha256(metrics_path.read_bytes())
    for m in sorted(manifests_dir.glob("*.sha256")):
        h.update(m.read_bytes())
    short = {"xlm-roberta-base": "xlmr", "google/muril-base-cased": "muril"}.get(backbone, "model")
    return f"text-{short}-{datetime.now(UTC):%Y.%m.%d}-{h.hexdigest()[:4]}"


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--detector", default="text")
    p.add_argument("--uri", required=True, help="where the artifact is stored, e.g. hf://org/repo")
    a = p.parse_args(argv)
    version = (a.artifact / "version.txt").read_text().strip()
    metrics = json.loads((a.artifact / "metrics.json").read_text())
    eng = create_engine(os.environ["DATABASE_URL"])
    with eng.begin() as c:
        c.execute(text(
            "INSERT INTO model_versions (id, detector, version, artifact_uri, metrics, "
            "training_data_hash, status) VALUES (:id, :d, :v, :u, :m, :h, 'candidate')"),
            {"id": f"mv_{hashlib.sha1(version.encode()).hexdigest()[:26]}", "d": a.detector,
             "v": version, "u": a.uri, "m": json.dumps(metrics), "h": metrics.get("data_hash", "")})
    print("registered", version)


if __name__ == "__main__":
    main()
```

Add `quantized` and a quantised-vs-fp32 check to `evaluate.py`: when `model.fp32.onnx` exists, run both predictors and write `metrics["quantized"] = True` and `metrics["fp32_macro_f1"]`; if the drop ≥ 1 point, print a warning and set `metrics["quantization_regressed"] = True` (serving then uses `TEXT_MODEL_FILE=model.fp32.onnx`).

- [ ] **Step 3: Run smoke test → pass; commit; run export on the real Colab model; evaluate; register the candidate.** <!-- Phase 1 run: exported, evaluated and uploaded to Aynkhn/moderation-artifacts; registration in model_versions waits for the deployed database -->

```bash
git add -A && git commit -m "feat(ml): ONNX export, int8 quantisation, ONNX predictor, model registration"
```

---

## Track C — Serving in the API

### Task 10: `OnnxTextDetector` behind the registry

**Files:**
- Create: `apps/api/moderation_api/detectors/text_onnx.py`
- Modify: `apps/api/pyproject.toml` (add `onnxruntime>=1.18`, `tokenizers>=0.19`, `numpy>=1.26`), `apps/api/moderation_api/settings.py` (`text_model_file: str = "model.onnx"`), `apps/api/moderation_api/detectors/registry.py` (pass `model_file`)
- Test: `apps/api/tests/test_text_onnx.py` using a tiny ONNX artifact built once by `tests/fixtures/build_tiny_artifact.py` (committed script; fixture generated into `tmp_path_factory` on first use so no binary is committed)

**Interfaces:**
- Produces: `OnnxTextDetector(path, threads=2, model_file="model.onnx", max_len=256)` implementing `Detector` with `name="text"`, `version` from `version.txt`; uses the `tokenizers` library directly (`Tokenizer.from_file(path/"tokenizer/tokenizer.json")`) so `transformers` is not a runtime dependency.

- [x] **Step 1: Fixture builder** `apps/api/tests/fixtures/build_tiny_artifact.py` — a script that, when run with the `ml` package installed, trains the tiny backbone for one step and exports to a given dir (reuses Task 9 functions). In CI the `api` job installs `ml` CPU extras and runs it once into `${{ runner.temp }}/tiny-text`, exporting `TINY_TEXT_ARTIFACT`. Locally the test is skipped if the env var is missing.

- [x] **Step 2: Failing test**

```python
import os

import pytest

from moderation_api.detectors.base import DetectorInput
from moderation_api.detectors.text_onnx import OnnxTextDetector

ART = os.environ.get("TINY_TEXT_ARTIFACT")
pytestmark = pytest.mark.skipif(not ART, reason="TINY_TEXT_ARTIFACT not set")


def test_onnx_detector_contract():
    d = OnnxTextDetector(ART)
    d.load()
    assert d.health() and d.version
    out = d.predict(DetectorInput(text="some words here", normalized_text="some words here"))
    assert set(out.scores) == {"hate", "offensive", "harassment", "neutral"}
    assert abs(sum(out.scores.values()) - 1) < 1e-3
    assert out.label == max(out.scores, key=out.scores.get)


def test_registry_loads_onnx(monkeypatch):
    from moderation_api.detectors.registry import DetectorRegistry
    from moderation_api.settings import Settings

    reg = DetectorRegistry(Settings(_env_file=None, text_detector="onnx", text_model_path=ART))
    reg.load_all()
    assert reg.health()["text"] == "ok"
```

- [x] **Step 3: Implement `text_onnx.py`**

```python
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from moderation_api.detectors.base import (
    DetectorInput, DetectorOutput, Explanation, Label, TargetGroup,
)
from moderation_api.detectors.explain import occlusion_spans


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class OnnxTextDetector:
    name = "text"

    def __init__(self, path: str, threads: int = 2, model_file: str = "model.onnx",
                 max_len: int = 256) -> None:
        self.path = Path(path)
        self.threads, self.model_file, self.max_len = threads, model_file, max_len
        self.version = ""
        self._sess = None

    def load(self) -> None:
        self.version = (self.path / "version.txt").read_text().strip()
        self.labels: list[Label] = json.loads((self.path / "labels.json").read_text())
        self.targets: list[TargetGroup] = json.loads((self.path / "targets.json").read_text())
        self.tok = Tokenizer.from_file(str(self.path / "tokenizer" / "tokenizer.json"))
        self.tok.enable_truncation(self.max_len)
        self.tok.enable_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        self._sess = ort.InferenceSession(str(self.path / self.model_file), so,
                                          providers=["CPUExecutionProvider"])

    def health(self) -> bool:
        return self._sess is not None

    def _run(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        encs = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        logits, tlogits = self._sess.run(None, {"input_ids": ids, "attention_mask": mask})
        return _softmax(logits), 1 / (1 + np.exp(-tlogits))

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        texts = [i.normalized_text or i.text or "" for i in inps]
        probs, tprobs = self._run(texts)
        outs = []
        for inp, p, tp in zip(inps, probs, tprobs, strict=True):
            scores = {lbl: float(v) for lbl, v in zip(self.labels, p, strict=True)}
            label = max(scores, key=scores.get)
            targets = [t for t, v in zip(self.targets, tp, strict=True) if v > 0.5] \
                if label in ("hate", "harassment") else []
            if label == "neutral":
                expl = Explanation(method="none", normalized_text=inp.normalized_text)
            else:
                spans = occlusion_spans(inp.text or "", label, self.labels, self._run)
                expl = Explanation(method="occlusion", spans=spans,
                                   normalized_text=inp.normalized_text)
            outs.append(DetectorOutput(label=label, scores=scores, target_groups=targets,
                                       explanation=expl, model_version=self.version,
                                       language=inp.language))
        return outs

    def predict(self, inp: DetectorInput) -> DetectorOutput:
        return self.predict_batch([inp])[0]
```

Registry change: `OnnxTextDetector(s.text_model_path, threads=s.onnx_threads, model_file=s.text_model_file)`.

- [x] **Step 4: Run (with the fixture artifact) → pass; commit** `git commit -m "feat(api): ONNX text detector behind the registry"`

---

### Task 11: Occlusion explanations

**Files:**
- Create: `apps/api/moderation_api/detectors/explain.py`
- Test: `apps/api/tests/test_explain.py` (pure function with a fake scorer; no model)

**Interfaces:**
- Produces: `occlusion_spans(text: str, label: str, labels: list[str], run: Callable[[list[str]], tuple[np.ndarray, np.ndarray]], max_words: int = 32, top_k: int = 10, mask_token: str = "<mask>") -> list[Span]`; offsets into `text`; weights normalised to [0,1], sorted descending.

- [x] **Step 1: Failing test**

```python
import numpy as np

from moderation_api.detectors.explain import occlusion_spans

LABELS = ["hate", "offensive", "harassment", "neutral"]


def fake_run(texts):
    # hate prob = 0.9 if the word "bad" is present else 0.1
    probs = np.array([[0.9, 0.0, 0.0, 0.1] if "bad" in t else [0.1, 0.0, 0.0, 0.9] for t in texts])
    return probs, np.zeros((len(texts), 9))


def test_occlusion_finds_trigger_word():
    text = "you are bad people"
    spans = occlusion_spans(text, "hate", LABELS, fake_run)
    assert spans[0].text == "bad" and spans[0].weight == 1.0
    assert text[spans[0].start:spans[0].end] == "bad"
    assert all(s.weight <= 1.0 for s in spans)


def test_occlusion_empty_when_no_drop():
    assert occlusion_spans("bad bad", "hate", LABELS, fake_run) == []  # masking one still leaves "bad"
```

- [x] **Step 2: Implement**

```python
import re
from collections.abc import Callable

import numpy as np

from moderation_api.detectors.base import Span

_WORD = re.compile(r"\S+")


def occlusion_spans(text: str, label: str, labels: list[str], run: Callable, max_words: int = 32,
                    top_k: int = 10, mask_token: str = "<mask>") -> list[Span]:
    words = list(_WORD.finditer(text))[:max_words]
    if not words:
        return []
    li = labels.index(label)
    variants = [text[: m.start()] + mask_token + text[m.end():] for m in words]
    probs, _ = run([text, *variants])
    base = probs[0][li]
    drops = np.clip(base - probs[1:, li], 0, None)
    if drops.max() <= 0:
        return []
    weights = drops / drops.max()
    order = np.argsort(-weights)[:top_k]
    return [Span(start=words[i].start(), end=words[i].end(), text=words[i].group(0),
                 weight=float(weights[i])) for i in order if weights[i] > 0]
```

- [x] **Step 3: Run → pass; commit** `git commit -m "feat(api): occlusion-based span explanations"`

---

### Task 12: Trained language identifier (`charngram`)

**Files:**
- Create: `ml/moderation_ml/train/langid_train.py`
- Modify: `apps/api/moderation_api/langid.py` (loader), `apps/api/moderation_api/main.py` (choose by `settings.langid_detector`), `apps/api/pyproject.toml` (add `scikit-learn>=1.5`, `joblib>=1.4`)
- Test: `ml/tests/test_langid_train.py`, `apps/api/tests/test_langid.py` (extend)

**Interfaces:**
- Produces: `train_langid(records) -> Pipeline` (char 1–4-gram TF-IDF + LogisticRegression) saved to `artifacts/langid/model.joblib` + `version.txt`; API `CharNgramLangId(path)` with `detect(text) -> Lang`; `detect_language` becomes a thin call into `app.state.langid` (heuristic or charngram), chosen at startup.

- [x] **Step 1: Failing test (ml)**

```python
from moderation_ml.schema import Record
from moderation_ml.train.langid_train import train_langid


def test_langid_trains_and_predicts():
    recs = [Record(id=f"e{i}", dataset="d", text="this is english text number " + str(i),
                   language="en", label="neutral") for i in range(20)]
    recs += [Record(id=f"u{i}", dataset="d", text="yeh urdu roman mein likha hai bhai " + str(i),
                    language="ur-Latn", label="neutral") for i in range(20)]
    recs += [Record(id=f"s{i}", dataset="d", text="یہ اردو میں لکھا ہوا جملہ ہے " + str(i),
                    language="ur", label="neutral") for i in range(20)]
    m = train_langid(recs)
    assert m.predict(["kya haal hai bhai"])[0] == "ur-Latn"
    assert m.predict(["hello how are you"])[0] == "en"
```

- [x] **Step 2: Implement `langid_train.py`**

```python
import argparse
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from moderation_ml.schema import Record, read_jsonl


def train_langid(records: list[Record]) -> Pipeline:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit([r.text for r in records], [r.language for r in records])
    return pipe


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("artifacts/langid"))
    a = p.parse_args(argv)
    recs = [r for f in sorted(a.data.glob("*.jsonl")) for r in read_jsonl(f) if r.split == "train"]
    pipe = train_langid(recs)
    a.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, a.out / "model.joblib")
    (a.out / "version.txt").write_text("langid-charngram-v1")
    test = [r for f in sorted(a.data.glob("*.jsonl")) for r in read_jsonl(f) if r.split == "test"]
    acc = sum(p == r.language for p, r in zip(pipe.predict([r.text for r in test]), test,
                                                strict=True)) / max(1, len(test))
    print(f"langid test accuracy {acc:.4f} (target >= 0.97)")


if __name__ == "__main__":
    main()
```

- [x] **Step 3: API side** — in `apps/api/moderation_api/langid.py` add:

```python
class HeuristicLangId:
    def detect(self, text: str) -> Lang:
        return detect_language(text)


class CharNgramLangId:
    def __init__(self, path: str) -> None:
        import joblib

        self._pipe = joblib.load(f"{path}/model.joblib")

    def detect(self, text: str) -> Lang:
        return self._pipe.predict([text])[0]


def build_langid(settings):
    if settings.langid_detector == "charngram":
        return CharNgramLangId(settings.langid_model_path)
    return HeuristicLangId()
```
`main.py`: `app.state.langid = build_langid(settings)`; `routers/moderate.py`: `lang = body.language if body.language != "auto" else request.app.state.langid.detect(body.text)`. Add a test that with `langid_detector="heuristic"` the response still reports `ur-Latn` for Roman Urdu text.

- [x] **Step 4: Run → pass; commit** `git commit -m "feat: trained char n-gram language id with heuristic fallback"`

---

## Track D — Developer console

### Task 13: Console JWT auth and `/v1/keys` endpoints in the API

**Files:**
- Create: `apps/api/moderation_api/auth_console.py`, `apps/api/moderation_api/routers/keys.py`, `apps/api/moderation_api/schemas/keys.py`
- Modify: `apps/api/pyproject.toml` (add `pyjwt[crypto]>=2.9`), `main.py`
- Test: `apps/api/tests/test_keys.py` (JWT signed with a test secret)

**Interfaces:**
- Produces: `require_console_user(request, db) -> User` verifying an HS256 Supabase JWT with `settings.supabase_jwt_secret` (claims `sub`, `email`), upserting `users`; `POST /v1/keys {name, environment}` → 201 `{id, name, prefix, key, created_at}`; `GET /v1/keys` → `[{id, name, prefix, environment, created_at, revoked_at}]`; `DELETE /v1/keys/{id}` → 204 (owner only, else 404).

- [x] **Step 1: Failing tests**

```python
import jwt
import pytest


@pytest.fixture
def jwt_auth(settings):
    settings.supabase_jwt_secret = "test-secret"
    tok = jwt.encode({"sub": "u_jwt", "email": "j@example.com", "aud": "authenticated"},
                     "test-secret", algorithm="HS256")
    return {"Authorization": f"Bearer {tok}"}


def test_create_list_revoke(client, jwt_auth):
    r = client.post("/v1/keys", json={"name": "prod", "environment": "live"}, headers=jwt_auth)
    assert r.status_code == 201 and r.json()["key"].startswith("mk_live_")
    kid = r.json()["id"]
    lst = client.get("/v1/keys", headers=jwt_auth).json()
    assert lst[0]["id"] == kid and "key" not in lst[0]
    assert client.delete(f"/v1/keys/{kid}", headers=jwt_auth).status_code == 204
    assert client.get("/v1/keys", headers=jwt_auth).json()[0]["revoked_at"]


def test_api_key_cannot_manage_keys(client, auth):
    assert client.get("/v1/keys", headers=auth).status_code == 401


def test_bad_jwt(client, settings):
    settings.supabase_jwt_secret = "test-secret"
    assert client.get("/v1/keys", headers={"Authorization": "Bearer nope"}).status_code == 401
```

- [x] **Step 2: Implement**

`auth_console.py`:
```python
import jwt
from fastapi import Depends, Request
from sqlalchemy.orm import Session

from moderation_api.db.models import User
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError


def require_console_user(request: Request, db: Session = Depends(get_db)) -> User:
    header = request.headers.get("authorization", "")
    token = header.removeprefix("Bearer ").strip()
    if not token or token.startswith("mk_"):
        raise ApiError(401, "unauthorized", "console session required")
    secret = request.app.state.settings.supabase_jwt_secret
    try:
        claims = jwt.decode(token, secret, algorithms=["HS256"], audience="authenticated")
    except jwt.PyJWTError as e:
        raise ApiError(401, "unauthorized", "invalid session token") from e
    user = db.get(User, claims["sub"])
    if user is None:
        user = User(id=claims["sub"], email=claims.get("email", ""))
        db.add(user)
        db.commit()
    return user
```

`schemas/keys.py`:
```python
from typing import Literal

from pydantic import BaseModel, Field


class KeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    environment: Literal["live", "test"] = "test"


class KeyCreated(BaseModel):
    id: str
    name: str
    prefix: str
    key: str
    created_at: str


class KeyOut(BaseModel):
    id: str
    name: str
    prefix: str
    environment: str
    created_at: str
    revoked_at: str | None
```

`routers/keys.py`:
```python
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from moderation_api.auth import generate_key
from moderation_api.auth_console import require_console_user
from moderation_api.db.models import ApiKey, User
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.ids import new_id
from moderation_api.schemas.keys import KeyCreate, KeyCreated, KeyOut

router = APIRouter(prefix="/v1/keys")


def _iso(dt) -> str | None:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


@router.post("", response_model=KeyCreated, status_code=201)
def create(body: KeyCreate, user: User = Depends(require_console_user),
           db: Session = Depends(get_db)) -> KeyCreated:
    key, prefix, h = generate_key(body.environment)
    row = ApiKey(id=new_id("key"), user_id=user.id, name=body.name, environment=body.environment,
                 prefix=prefix, key_hash=h)
    db.add(row)
    db.commit()
    db.refresh(row)
    return KeyCreated(id=row.id, name=row.name, prefix=prefix, key=key, created_at=_iso(row.created_at))


@router.get("", response_model=list[KeyOut])
def list_keys(user: User = Depends(require_console_user), db: Session = Depends(get_db)):
    rows = db.query(ApiKey).filter_by(user_id=user.id).order_by(ApiKey.created_at.desc()).all()
    return [KeyOut(id=r.id, name=r.name, prefix=r.prefix, environment=r.environment,
                   created_at=_iso(r.created_at), revoked_at=_iso(r.revoked_at)) for r in rows]


@router.delete("/{key_id}", status_code=204)
def revoke(key_id: str, user: User = Depends(require_console_user),
           db: Session = Depends(get_db)) -> Response:
    row = db.get(ApiKey, key_id)
    if row is None or row.user_id != user.id:
        raise ApiError(404, "not_found", "key not found")
    row.revoked_at = datetime.now(UTC)
    db.commit()
    return Response(status_code=204)
```

- [x] **Step 3: Run → pass; commit** `git commit -m "feat(api): console JWT auth and API key management endpoints"`

---

### Task 14: Console scaffold, auth, keys page

**Files:**
- Create: `apps/console/` via `npx create-next-app@latest console --ts --tailwind --app --eslint --src-dir --import-alias "@/*" --use-npm`, then `npx shadcn@latest init -d` and `npx shadcn@latest add button card input dialog table badge toast tabs`
- Create: `src/lib/api.ts`, `src/lib/supabase.ts`, `src/app/login/page.tsx`, `src/app/keys/page.tsx`, `src/components/key-create-dialog.tsx`, `.env.example` (`NEXT_PUBLIC_API_BASE_URL`, `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`)
- Test: `src/lib/api.test.ts` (Vitest, fetch mocked); CI `console` job (`npm ci && npm run lint && npm run build && npx vitest run`)

**Interfaces:**
- Produces: `apiFetch<T>(path, init, token) -> Promise<T>` that sets `Authorization: Bearer ${token}` and throws `ApiProblem` (parsed problem+json) on non-2xx; `useSession()` hook returning the Supabase access token; pages `/login` (magic link), `/keys` (list, create with one-time secret dialog + copy, revoke).

- [x] **Step 1: Failing Vitest** `src/lib/api.test.ts`

```ts
import { describe, expect, it, vi } from "vitest";
import { apiFetch, ApiProblem } from "./api";

describe("apiFetch", () => {
  it("throws ApiProblem on problem+json", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(
      JSON.stringify({ type: "x/rate_limited", title: "Rate limit exceeded", status: 429, detail: "d", instance: "/v1/x", request_id: "req_1" }),
      { status: 429, headers: { "content-type": "application/problem+json" } })));
    await expect(apiFetch("/v1/x", {}, "tok")).rejects.toBeInstanceOf(ApiProblem);
  });
  it("returns json and sends bearer", async () => {
    const f = vi.fn(async () => new Response(JSON.stringify({ ok: 1 }), { status: 200 }));
    vi.stubGlobal("fetch", f);
    expect(await apiFetch("/v1/x", {}, "tok")).toEqual({ ok: 1 });
    expect((f.mock.calls[0][1] as RequestInit).headers).toMatchObject({ Authorization: "Bearer tok" });
  });
});
```

- [x] **Step 2: Implement `src/lib/api.ts`**

```ts
export class ApiProblem extends Error {
  constructor(public problem: { type: string; title: string; status: number; detail: string; request_id?: string; errors?: unknown[] }) {
    super(problem.title);
  }
}
const BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export async function apiFetch<T>(path: string, init: RequestInit = {}, token?: string): Promise<T> {
  const headers: Record<string, string> = { "content-type": "application/json", ...(init.headers as Record<string, string>) };
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(`${BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ type: "unknown", title: res.statusText, status: res.status, detail: "" }));
    throw new ApiProblem(body);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}
```

`src/lib/supabase.ts`: `createBrowserClient(NEXT_PUBLIC_SUPABASE_URL, NEXT_PUBLIC_SUPABASE_ANON_KEY)` from `@supabase/ssr`; `useSession()` subscribes to `onAuthStateChange` and exposes `session?.access_token`.

`/login`: email input → `supabase.auth.signInWithOtp({ email, options: { emailRedirectTo: origin + "/keys" } })`; shows "check your email".

`/keys`: table of `GET /v1/keys`; "Create key" dialog (name, environment) → `POST /v1/keys` → modal shows `key` once with a Copy button and warning; "Revoke" button → `DELETE` with confirm.

- [x] **Step 3: Playwright** `e2e/keys.spec.ts`: against API (`TEXT_DETECTOR=stub`, `SUPABASE_JWT_SECRET=test-secret`) with a JWT injected into local storage via a test-only route `/__test/session?token=` (enabled only when `NEXT_PUBLIC_E2E=1`): create key → secret visible → revoke → badge "revoked".

- [x] **Step 4: `npm run lint && npm run build && npx vitest run` → pass; commit** `git commit -m "feat(console): Next.js scaffold, Supabase login, API keys page"`

---

### Task 15: Playground (text tab) with span highlighting

**Files:**
- Create: `src/app/playground/page.tsx`, `src/components/key-picker.tsx`, `src/components/highlighted-text.tsx`, `src/components/decision-card.tsx`, `src/lib/spans.ts`
- Test: `src/lib/spans.test.ts`

**Interfaces:**
- Produces: `mergeSpans(text, spans) -> Array<{text, weight|null}>` splitting the original text into segments with the max overlapping weight; `<HighlightedText text spans/>`; `<DecisionCard decision/>` showing label badge, confidence bar, severity, action, targets; "Copy as curl" and "Report wrong label" (opens a dialog that posts `/v1/feedback`).

- [x] **Step 1: Failing test**

```ts
import { expect, it } from "vitest";
import { mergeSpans } from "./spans";

it("splits text by spans with weights", () => {
  const segs = mergeSpans("you are bad people", [{ start: 8, end: 11, text: "bad", weight: 1 }]);
  expect(segs).toEqual([{ text: "you are ", weight: null }, { text: "bad", weight: 1 }, { text: " people", weight: null }]);
});
it("handles overlapping spans by max weight", () => {
  const segs = mergeSpans("abcd", [{ start: 0, end: 3, text: "abc", weight: 0.4 }, { start: 1, end: 4, text: "bcd", weight: 0.9 }]);
  expect(segs.map(s => s.weight)).toEqual([0.4, 0.9, 0.9]);
});
```

- [x] **Step 2: Implement `spans.ts`**

```ts
export type Span = { start: number; end: number; text: string; weight: number };
export type Segment = { text: string; weight: number | null };

export function mergeSpans(text: string, spans: Span[]): Segment[] {
  const w = new Array<number | null>(text.length).fill(null);
  for (const s of spans) for (let i = s.start; i < s.end && i < text.length; i++) w[i] = Math.max(w[i] ?? 0, s.weight);
  const out: Segment[] = [];
  for (let i = 0; i < text.length; i++) {
    const last = out[out.length - 1];
    if (last && last.weight === w[i]) last.text += text[i];
    else out.push({ text: text[i], weight: w[i] });
  }
  return out;
}
```

- [x] **Step 3: Page** — key picker (from `/v1/keys`; the user pastes the secret for the session, kept in React state only), textarea, language select, Submit → `POST /v1/moderate/text` with the pasted key → `<DecisionCard/>` + `<HighlightedText/>` (background `rgba(220,38,38,${0.15+0.6*weight})`, title shows weight) + raw JSON toggle + latency and `request_id`. Playwright `e2e/playground.spec.ts`: enter "you stubhate people" → badge "hate", highlighted "stubhate".

- [x] **Step 4: Tests pass; commit** `git commit -m "feat(console): text playground with span highlighting and feedback"`

---

### Task 16: Usage page and docs page

**Files:**
- Create: `src/app/usage/page.tsx` (date range, `GET /v1/usage`, stacked bar by label per day using `recharts`), `src/app/docs/page.tsx` (quickstart in curl/Python/JS + iframe to `${API}/docs`), `src/app/page.tsx` (landing with the same three snippets and limitations note)
- Test: `src/lib/usage.test.ts` for `toChartRows(usage) -> Array<{date, hate, offensive, harassment, neutral}>`

- [x] Write the failing test, implement `toChartRows`, build the pages, `npm run build` passes, commit `git commit -m "feat(console): usage chart, docs and landing pages"`.

---

### Task 17: Console Dockerfile, Vercel config, CI

**Files:**
- Create: `apps/console/Dockerfile` (multi-stage, `output: "standalone"`), `apps/console/vercel.json` (none needed beyond root dir; document in README), add `console` service to `infra/docker-compose.yml`, CI `console` job

- [ ] `docker compose up console` serves `:3000`; CI job green; commit `git commit -m "chore(console): Dockerfile, compose service, CI job"`. <!-- Phase 1 run: compose verified locally; CI not yet run -->

---

## Track E — Load test and deployment

### Task 18: k6 load test

**Files:**
- Create: `infra/k6/text.js`, `infra/k6/README.md`, Makefile `load` target

- [x] **Step 1: `infra/k6/text.js`**

```js
import http from "k6/http";
import { check } from "k6";

export const options = {
  stages: [{ duration: "1m", target: 50 }, { duration: "3m", target: 50 }, { duration: "30s", target: 0 }],
  thresholds: { http_req_duration: ["p(95)<300"], http_req_failed: ["rate<0.01"] },
};
const BASE = __ENV.API_BASE_URL || "http://localhost:8000";
const KEY = __ENV.API_KEY;
const texts = open("./samples.txt").split("\n").filter(Boolean);

export default function () {
  const body = JSON.stringify({ text: texts[Math.floor(Math.random() * texts.length)] });
  const res = http.post(`${BASE}/v1/moderate/text`, body, {
    headers: { "content-type": "application/json", Authorization: `Bearer ${KEY}` },
  });
  check(res, { "200": (r) => r.status === 200, "has model_version": (r) => r.json("model_version") !== undefined });
}

export function handleSummary(data) {
  return { "infra/k6/results/latest.json": JSON.stringify(data, null, 2) };
}
```

`infra/k6/samples.txt`: 200 lines mixing en / ur / ur-Latn **synthetic** sentences (written by the team, not user content), 10–60 words.

- [ ] **Step 2:** Makefile: `load:\n\tk6 run -e API_BASE_URL=$(API_BASE_URL) -e API_KEY=$(API_KEY) infra/k6/text.js`. Run locally against the ONNX model with the key's `rate_limit_per_min` raised to 100000 for the load key. Copy `latest.json` to `infra/k6/results/<date>/text.json` and commit it. Record p50/p95 and RPS in `docs/phase-reports/phase1.md`. <!-- Phase 1 run: run on the laptop with a latency-only model; target not met, see docs/phase-reports/phase1.md -->

If p95 ≥ 300 ms on the laptop: set `ONNX_THREADS=4`, reduce `max_len` to 128 for texts under 400 chars (dynamic), and run occlusion only for `confidence ≥ 0.6`; re-measure and document each change.

---

### Task 19: Free-tier deployment

**Files:**
- Create: `apps/api/scripts/fetch_artifacts.py`, `infra/hf-space/README.md` (Space config: Docker SDK, `app_port: 8000`), `.github/workflows/deploy-api.yml`, `docs/deploy.md`

**Interfaces:**
- Produces: `fetch_artifacts.py` downloads `artifacts/text` and `artifacts/langid` from a private Hugging Face model repo (`HF_MODEL_REPO`, `HF_TOKEN`) at container start when `TEXT_MODEL_PATH` is empty; Dockerfile `CMD` becomes `python scripts/fetch_artifacts.py && alembic upgrade head && uvicorn ...`.

- [ ] **Step 1:** Upload artifacts: `huggingface-cli upload <org>/moderation-text-artifacts artifacts/text text --private`. <!-- Phase 1 run: needs an HF account -->
- [ ] **Step 2:** Create Supabase project; set `DATABASE_URL` (pooler, `?sslmode=require`), `SUPABASE_JWT_SECRET`, `CORS_ORIGINS=https://<console>.vercel.app`. <!-- Phase 1 run: needs a Supabase project -->
- [ ] **Step 3:** Create the HF Space (Docker), push `apps/api` with `infra/hf-space/Dockerfile` (copies the same image), set secrets `DATABASE_URL`, `HF_TOKEN`, `HF_MODEL_REPO`, `TEXT_DETECTOR=onnx`, `LANGID_DETECTOR=charngram`, `ENV=prod`, `ENFORCE_ACTIVE_VERSION=false` (Phase 3 turns it on). <!-- Phase 1 run: needs an HF Space -->
- [ ] **Step 4:** Deploy console to Vercel (root `apps/console`, env `NEXT_PUBLIC_API_BASE_URL`, Supabase vars). <!-- Phase 1 run: needs a Vercel project -->
- [x] **Step 5:** `deploy-api.yml`: on push to `main` with CI green, `git push` to the Space remote using `HF_TOKEN`.
- [ ] **Step 6:** Smoke: `curl https://<space>.hf.space/health`; create a key in the console; run `make load API_BASE_URL=https://<space>.hf.space` from a laptop; record results. If the free Space cannot hold 50 RPS, record the achieved number and the p95 on a 2-vCPU container as the official figure, with the reason. <!-- Phase 1 run: needs the deployment -->
- [x] **Step 7:** `docs/deploy.md` documents every secret and step; commit `git commit -m "chore: free-tier deployment (HF Space, Supabase, Vercel) and artifact fetch"`.

---

## Phase 1 exit checklist

- [ ] `own` labelled, κ ≥ 0.70 per label, `ml/data/manifests/own.sha256` committed
- [ ] `metrics.json` for baseline and XLM-R; targets met on held-out (en ≥ 0.75, ur ≥ 0.70, ur-Latn ≥ 0.65); `own` reported in `docs/phase-reports/phase1.md` <!-- targets met by text-xlmr-2026.12.09-09a2 (en 0.772, ur 0.858, ur-Latn 0.774); open: `own` not collected -->
- [x] langid ≥ 97 % three-way accuracy <!-- 0.9973 on public data; see phase report caveat -->
- [ ] API serves int8 ONNX with occlusion spans; k6: p95 < 300 ms at 50 req/s (or documented alternative)
- [ ] Console: login, keys, playground (text), usage, docs; Vitest + Playwright green
- [ ] Public API + console URLs; quickstart verified by one person outside the team in < 30 min

## Self-review notes

- Spec coverage: datasets table (Task 2–3), labelling process and κ (Task 5), normalisation seam (Phase 2, by design), langid both modes (Task 12), models/export/serving/explanations (Tasks 7–11), evaluation schema (Task 6), console pages for Phase 1 (Tasks 14–16), hosting and load test (Tasks 18–19). Image/thread detectors and review UI are later phases.
- Type consistency: `Record` fields identical across unify/split/evaluate/train; `OnnxPredictor` (ml) and `OnnxTextDetector` (api) both read `labels.json`, `targets.json`, `version.txt`, `tokenizer/`; `occlusion_spans(text, label, labels, run)` signature matches its call in `text_onnx.py`; `apiFetch`/`ApiProblem` reused by every console page.
- Known external dependencies (not placeholders): Kaggle credentials, Hateful-Memes-style manual downloads for `hocurdu`/`ruold`, YouTube API key, ethics approval, Colab GPU, Supabase/HF/Vercel accounts. Each has a documented manual step and a skip path in tests.
