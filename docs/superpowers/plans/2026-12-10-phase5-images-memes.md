# Phase 5 — Images and Memes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `POST /v1/moderate/image`: OCR (English + Urdu script) plus a CLIP image/text fusion head, fused with the existing text detector, with word spans and image regions as explanations, a playground Image tab, and metrics on Hateful Memes and our own Pakistani memes.

**Architecture:** `ml/moderation_ml/image/` holds the meme data schema, frozen-CLIP embedding, a small fusion head (2-layer MLP) and evaluation; it writes `artifacts/image/` (CLIP weights, `fusion_head.pt`, `config.json`, `version.txt`, `metrics.json`). `apps/api` gains a torch-free helper module, a stub image detector for tests, and `ImageClipDetector` (easyocr + CLIP + head, explanations deferred to a background task like text). The console playground gets an Image tab with a region overlay. CLIP stays frozen, so training runs on a laptop CPU; no Kaggle run is needed.

**Tech Stack:** Python 3.12, torch (CPU), transformers `CLIPModel` (`openai/clip-vit-base-patch32`), easyocr (`["ur", "en"]`), Pillow, scikit-learn; FastAPI multipart; Next.js console (Base UI tabs), Vitest, Playwright; Hugging Face Space (Docker) for serving.

## Global Constraints

- Labels `hate | offensive | harassment | neutral`; image detector `name = "image"`; every response carries `model_version`.
- Request limits (spec 02): image PNG/JPEG/WEBP, ≤ 5 MB (`MAX_IMAGE_BYTES`); caption ≤ 2,000 chars; `language` in `auto|en|ur|ur-Latn`.
- Errors (spec 02): 400 `validation_error`, 413 `payload_too_large`, 415 `unsupported_media_type`, 422 `unsupported_language`, 503 `detector_unavailable`; all problem+json.
- Pipeline (spec 07): OCR on the image resized to longest side 1024; CLIP at 224; fusion `scores = α·text + (1−α)·head`, α default 0.5, tuned; at most 3 Grad-CAM regions; `regions` are fractions of image width/height; spans are over `ocr_text + " " + caption` (empty parts dropped).
- Version string `image-clip-{YYYY.MM.DD}-{sha4}`.
- Artifact layout `artifacts/image/{clip/, fusion_head.pt, config.json, labels.json, version.txt, metrics.json}`.
- Heavy imports (`torch`, `transformers`, `easyocr`, `PIL`) only inside `ImageClipDetector.load()`/methods; the API must start without them when `IMAGE_DETECTOR=none` or `stub`.
- Seed `20261205`. Raw images, CSVs and embeddings stay in `data/` (git-ignored); only `ml/data/manifests/*.sha256` are committed.
- `ml/tests` run without network or GPU; `apps/api` tests that need torch use `pytest.importorskip("torch")`.
- Exit (spec 14): AUROC ≥ 0.75 on Hateful Memes dev-seen; `own_memes` (300–500) labelled and macro-F1 reported; p95 < 2 s on CPU; playground Image tab with region overlay.

## Decisions taken in this plan (spec changes land in the task that implements them)

1. **Phase order.** The owner chose to run Phase 5 before Phases 2–4 (recorded in `docs/spec/14-roadmap-gates.md`).
2. **MultiBully-Ex deferred.** Access needs a request to its authors and its file format is unknown here; the loader is added when the data is in hand. Spec 07 gets a note (Task 1).
3. **α is tuned on a 10 % hold-out of the training split, not on dev-seen**, so the dev-seen AUROC we report is not tuned on itself (Task 5, spec 07 note).
4. **Evaluation uses each dataset's provided meme text**, not OCR output; OCR quality is measured separately on a hand-checked Urdu sample (Task 6, spec 07 note).
5. **Image explanations are deferred** exactly like text: `predict()` returns `method: "pending"` and the background task stores `occlusion+gradcam` spans/regions (Task 10/11, spec 02 note).
6. **`language_detected` is `"und"`** when the image has no readable text and no caption (Task 10, spec 02 note).
7. **Images are not stored.** `requests.input_hash` is the SHA-256 of the image bytes; `input_text` (only when the key stores inputs) is the OCR text plus caption (Task 10).
8. A corrupt file with a valid PNG/JPEG/WEBP header is `415 unsupported_media_type` ("could not decode").

---

## File structure

```
ml/
  moderation_ml/image/
    __init__.py
    memes.py           MemeRecord, read/write, Hateful Memes unify, own-meme annotation merge, split, manifest, CLI
    clip_embed.py      ClipEncoder (frozen CLIP), embed_records with npz cache
    fusion.py          FusionHead, train_head, head_proba, fuse, tune_alpha, proba_matrix
    predictor.py       MemePredictor: artifact → fused probabilities (used by evaluation)
  moderation_ml/label/meme_guideline.md
  moderation_ml/train/finetune_meme.py   build_artifact + CLI
  moderation_ml/eval/evaluate_image.py   AUROC / macro-F1 / OCR word accuracy + CLI
  moderation_ml/export/register.py       make_version(..., detector=) (modify)
  tests/test_memes.py test_fusion.py test_clip_embed.py test_finetune_meme.py test_evaluate_image.py
apps/api/
  moderation_api/detectors/image_utils.py   sniff_image_type, InvalidImage, fuse_scores, OcrWord, join_text, regions_for_spans, cam_to_regions
  moderation_api/detectors/image_stub.py    StubImageDetector
  moderation_api/detectors/image_clip.py    ImageClipDetector
  moderation_api/detectors/registry.py      IMAGE_DETECTOR none|stub|clip (modify)
  moderation_api/schemas/moderate.py        ImageModerationJson, ImageModerationResponse (modify)
  moderation_api/routers/moderate.py        POST /v1/moderate/image (modify)
  moderation_api/services/explanations.py   detector name parameter (modify)
  moderation_api/services/logging.py        input_hash override (modify)
  scripts/fetch_artifacts.py                image artifacts (modify)
  scripts/bench_image.py                    CPU latency p50/p95
  Dockerfile, pyproject.toml                WITH_IMAGE build arg, [image] extra (modify)
  tests/test_image_utils.py test_image_endpoint.py test_image_clip.py test_bench_image.py
apps/console/
  src/lib/api.ts (FormData), src/lib/image.ts (+ test), src/lib/types.ts
  src/components/region-overlay.tsx, src/components/image-playground.tsx
  src/app/playground/page.tsx (tabs), e2e/playground-image.spec.ts, playwright.config.ts
infra/k6/image.js
docs/phase-reports/phase5.md
```

---

## Track A — Data

### Task 1: Meme record schema and Hateful Memes loader

**Files:**
- Create: `ml/moderation_ml/image/__init__.py` (empty), `ml/moderation_ml/image/memes.py`, `ml/tests/test_memes.py`
- Modify: `docs/spec/07-image-detector.md` (datasets note)

**Interfaces:**
- Produces: `MemeRecord` (pydantic: `id, dataset, image, text, label, target_groups, split, source_label`; `image` is a path relative to `data/raw`); `read_memes(path) -> list[MemeRecord]`; `write_memes(path, recs)`; `unify_hateful_memes(root: Path) -> list[MemeRecord]`; `write_meme_manifest(path, recs) -> str`.

- [x] **Step 1: Write the failing test**

`ml/tests/test_memes.py`:

```python
import json

from moderation_ml.image.memes import (
    MemeRecord,
    read_memes,
    unify_hateful_memes,
    write_meme_manifest,
    write_memes,
)


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_unify_hateful_memes(tmp_path):
    root = tmp_path / "hateful_memes"
    root.mkdir()
    _jsonl(root / "train.jsonl", [
        {"id": 1, "img": "img/00001.png", "label": 1, "text": "they are animals"},
        {"id": 2, "img": "img/00002.png", "label": 0, "text": "cute dog"},
    ])
    _jsonl(root / "dev_seen.jsonl", [{"id": 3, "img": "img/00003.png", "label": 0, "text": ""}])
    _jsonl(root / "test_unseen.jsonl", [{"id": 4, "img": "img/00004.png", "text": "x"}])
    recs = unify_hateful_memes(root)
    assert [(r.id, r.label, r.split) for r in recs] == [
        ("hateful_memes:1", "hate", "train"),
        ("hateful_memes:2", "neutral", "train"),
        ("hateful_memes:3", "neutral", "dev"),
    ]
    assert recs[0].image == "hateful_memes/img/00001.png"
    assert recs[0].source_label == "1"


def test_roundtrip_and_manifest(tmp_path):
    recs = [MemeRecord(id="a", dataset="d", image="d/a.png", label="hate", split="train")]
    write_memes(tmp_path / "m.jsonl", recs)
    assert read_memes(tmp_path / "m.jsonl") == recs
    h1 = write_meme_manifest(tmp_path / "m.sha256", recs)
    recs[0].label = "neutral"
    assert write_meme_manifest(tmp_path / "m2.sha256", recs) != h1
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && pytest tests/test_memes.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.image'`

- [x] **Step 3: Write minimal implementation**

`ml/moderation_ml/image/memes.py`:

```python
"""Meme records: one image + the text written on it + a label."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

Label = Literal["hate", "offensive", "harassment", "neutral"]

# Files of the licensed Hateful Memes release; files without labels (test_unseen) are skipped.
HM_SPLITS = {"train.jsonl": "train", "dev_seen.jsonl": "dev", "test_seen.jsonl": "test"}


class MemeRecord(BaseModel):
    id: str
    dataset: str
    image: str  # relative to data/raw, e.g. "hateful_memes/img/00001.png"
    text: str = ""  # text written in the image (provided by the dataset or transcribed)
    label: Label
    target_groups: list[str] = []
    split: Literal["train", "dev", "test", "unsplit"] = "unsplit"
    source_label: str = ""


def read_memes(path: Path) -> list[MemeRecord]:
    with open(path, encoding="utf-8") as f:
        return [MemeRecord.model_validate_json(line) for line in f if line.strip()]


def write_memes(path: Path, recs: list[MemeRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(r.model_dump_json() + "\n")


def unify_hateful_memes(root: Path) -> list[MemeRecord]:
    out: list[MemeRecord] = []
    for fname, split in HM_SPLITS.items():
        p = root / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "label" not in row:
                continue
            out.append(
                MemeRecord(
                    id=f"hateful_memes:{row['id']}",
                    dataset="hateful_memes",
                    image=f"{root.name}/{row['img']}",
                    text=row.get("text", ""),
                    label="hate" if int(row["label"]) == 1 else "neutral",
                    split=split,
                    source_label=str(row["label"]),
                )
            )
    return out


def write_meme_manifest(path: Path, recs: list[MemeRecord]) -> str:
    h = hashlib.sha256()
    for r in sorted(recs, key=lambda r: r.id):
        h.update(f"{r.id}\t{r.label}\t{r.split}\n".encode())
    digest = h.hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{digest}  {len(recs)} records\n")
    return digest


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Build meme record files")
    sub = p.add_subparsers(dest="cmd", required=True)
    hm = sub.add_parser("hateful", help="Hateful Memes (licensed release laid out under --root)")
    hm.add_argument("--root", type=Path, default=Path("data/raw/hateful_memes"))
    hm.add_argument("--out", type=Path, default=Path("data/processed/memes/hateful_memes.jsonl"))
    hm.add_argument("--manifest", type=Path, default=Path("ml/data/manifests/hateful_memes.sha256"))
    a = p.parse_args(argv)
    if a.cmd == "hateful":
        recs = unify_hateful_memes(a.root)
        write_memes(a.out, recs)
        print(f"{len(recs)} records, manifest {write_meme_manifest(a.manifest, recs)[:12]}")


if __name__ == "__main__":
    main()
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && pytest tests/test_memes.py -v`
Expected: PASS (2 tests)

- [x] **Step 5: Spec note**

In `docs/spec/07-image-detector.md`, under the datasets table, add:

```markdown
<!-- added during Phase 5 --> `multibully_ex` is deferred: access needs a request to its authors and its file layout is not known yet. Its loader is added to `ml/moderation_ml/image/memes.py` once the data is in hand. Hateful Memes is read from the licensed release laid out as `data/raw/hateful_memes/{img/, train.jsonl, dev_seen.jsonl, test_seen.jsonl}`.
```

- [x] **Step 6: Lint and commit**

```bash
cd ml && ruff check . && ruff format --check . && cd ..
git add ml/moderation_ml/image ml/tests/test_memes.py docs/spec/07-image-detector.md
git commit -m "feat(ml): meme record schema and Hateful Memes loader"
```

### Task 2: Own memes — guideline, annotation merge, agreement, split

**Files:**
- Create: `ml/moderation_ml/label/meme_guideline.md`
- Modify: `ml/moderation_ml/image/memes.py` (add functions + `own` CLI), `ml/tests/test_memes.py`

**Interfaces:**
- Consumes: `MemeRecord` (Task 1); `per_label_kappa(a, b, labels)` from `moderation_ml.label.agreement`; `LABELS`, `TARGET_GROUPS` from `moderation_ml.schema`; `SEED` from `moderation_ml.data.split`.
- Produces: `read_annotations(path) -> dict[str, dict]`; `merge_annotations(a, b, adjudicated=None) -> tuple[list[MemeRecord], list[str]]`; `meme_kappa(a, b) -> dict[str, float]`; `split_memes(recs, seed=SEED, ratios=(0.6, 0.2, 0.2)) -> list[MemeRecord]`; `write_disagreements(path, a, b, files)`.

Annotation CSV format (UTF-8, one row per image in `data/raw/own_memes/img/`):

| column | annotator A | annotator B |
| --- | --- | --- |
| `file` | `img/0001.jpg` | same |
| `text` | transcription of the text in the image | may be empty |
| `label` | `hate` / `offensive` / `harassment` / `neutral` | same |
| `target_groups` | `;`-separated, from the text guideline | same |

Disagreements go to `data/raw/own_memes/disagreements.csv` (`file,label_a,label_b,final`); a third person fills `final`.

- [x] **Step 1: Write the failing test** (append to `ml/tests/test_memes.py`)

```python
import pytest

from moderation_ml.image.memes import (
    meme_kappa,
    merge_annotations,
    read_annotations,
    split_memes,
    write_disagreements,
)


def _csv(path, header, rows):
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


def test_merge_annotations_with_adjudication(tmp_path):
    _csv(tmp_path / "a.csv", "file,text,label,target_groups", [
        "img/1.jpg,they are dogs,hate,religion",
        "img/2.jpg,good morning,neutral,",
        "img/3.jpg,tu pagal hai,offensive,",
    ])
    _csv(tmp_path / "b.csv", "file,text,label,target_groups", [
        "img/1.jpg,,hate,religion",
        "img/2.jpg,,neutral,",
        "img/3.jpg,,harassment,",
    ])
    a, b = read_annotations(tmp_path / "a.csv"), read_annotations(tmp_path / "b.csv")
    recs, unresolved = merge_annotations(a, b)
    assert [r.id for r in recs] == ["own_memes:img/1.jpg", "own_memes:img/2.jpg"]
    assert unresolved == ["img/3.jpg"]
    assert recs[0].image == "own_memes/img/1.jpg"
    assert recs[0].text == "they are dogs"
    assert recs[0].target_groups == ["religion"]

    write_disagreements(tmp_path / "d.csv", a, b, unresolved)
    assert "img/3.jpg,offensive,harassment," in (tmp_path / "d.csv").read_text()
    recs, unresolved = merge_annotations(a, b, adjudicated={"img/3.jpg": "harassment"})
    assert unresolved == [] and recs[2].label == "harassment"


def test_invalid_label_rejected(tmp_path):
    _csv(tmp_path / "a.csv", "file,text,label,target_groups", ["img/1.jpg,x,rude,"])
    with pytest.raises(ValueError, match="rude"):
        read_annotations(tmp_path / "a.csv")


def test_kappa_and_split():
    a = {f"f{i}": {"label": lbl} for i, lbl in enumerate(["hate", "neutral"] * 10)}
    assert meme_kappa(a, a)["hate"] == 1.0
    recs = [
        MemeRecord(id=f"own_memes:{i}", dataset="own_memes", image=f"own_memes/{i}.jpg",
                   label="hate" if i % 2 else "neutral")
        for i in range(50)
    ]
    out = split_memes(recs)
    counts = {s: sum(r.split == s for r in out) for s in ("train", "dev", "test")}
    assert counts == {"train": 30, "dev": 10, "test": 10}
    assert split_memes(recs)[0].split == out[0].split  # deterministic
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && pytest tests/test_memes.py -v`
Expected: FAIL with `ImportError: cannot import name 'meme_kappa'`

- [x] **Step 3: Implement** (add to `ml/moderation_ml/image/memes.py`; add `import csv`, `import random`, `from collections import defaultdict` at the top)

```python
from moderation_ml.data.split import SEED
from moderation_ml.label.agreement import per_label_kappa
from moderation_ml.schema import LABELS, TARGET_GROUPS


def read_annotations(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            label = row["label"].strip()
            if label not in LABELS:
                raise ValueError(f"{path}: {row['file']}: unknown label {label!r}")
            groups = [g.strip() for g in (row.get("target_groups") or "").split(";") if g.strip()]
            bad = [g for g in groups if g not in TARGET_GROUPS]
            if bad:
                raise ValueError(f"{path}: {row['file']}: unknown target groups {bad}")
            rows[row["file"].strip()] = {
                "text": (row.get("text") or "").strip(),
                "label": label,
                "target_groups": groups,
            }
    return rows


def meme_kappa(a: dict[str, dict], b: dict[str, dict]) -> dict[str, float]:
    files = sorted(set(a) & set(b))
    return per_label_kappa(
        [a[f]["label"] for f in files], [b[f]["label"] for f in files], list(LABELS)
    )


def merge_annotations(
    a: dict[str, dict], b: dict[str, dict], adjudicated: dict[str, str] | None = None
) -> tuple[list[MemeRecord], list[str]]:
    """Agreed or adjudicated images become records; the rest are returned as unresolved."""
    adjudicated = adjudicated or {}
    recs: list[MemeRecord] = []
    unresolved: list[str] = []
    for f in sorted(set(a) & set(b)):
        if a[f]["label"] == b[f]["label"]:
            label = a[f]["label"]
        elif adjudicated.get(f) in LABELS:
            label = adjudicated[f]
        else:
            unresolved.append(f)
            continue
        groups = sorted(set(a[f]["target_groups"]) | set(b[f]["target_groups"]))
        recs.append(
            MemeRecord(
                id=f"own_memes:{f}",
                dataset="own_memes",
                image=f"own_memes/{f}",
                text=a[f]["text"] or b[f]["text"],
                label=label,
                target_groups=groups if label != "neutral" else [],
            )
        )
    return recs, unresolved


def write_disagreements(path: Path, a: dict, b: dict, files: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label_a", "label_b", "final"])
        for name in files:
            w.writerow([name, a[name]["label"], b[name]["label"], ""])


def read_adjudicated(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["file"]: r["final"].strip() for r in csv.DictReader(f) if r["final"].strip()}


def split_memes(
    recs: list[MemeRecord], seed: int = SEED, ratios=(0.6, 0.2, 0.2)
) -> list[MemeRecord]:
    rng = random.Random(seed)
    by_label: dict[str, list[MemeRecord]] = defaultdict(list)
    for r in sorted(recs, key=lambda r: r.id):
        by_label[r.label].append(r)
    for group in by_label.values():
        rng.shuffle(group)
        n_train, n_dev = int(len(group) * ratios[0]), int(len(group) * ratios[1])
        for i, r in enumerate(group):
            r.split = "train" if i < n_train else "dev" if i < n_train + n_dev else "test"
    return recs
```

Extend `main()` with an `own` subcommand:

```python
    own = sub.add_parser("own", help="merge two annotators' CSVs for data/raw/own_memes")
    own.add_argument("--a", type=Path, default=Path("data/raw/own_memes/labels_a.csv"))
    own.add_argument("--b", type=Path, default=Path("data/raw/own_memes/labels_b.csv"))
    own.add_argument("--disagreements", type=Path,
                     default=Path("data/raw/own_memes/disagreements.csv"))
    own.add_argument("--out", type=Path, default=Path("data/processed/memes/own_memes.jsonl"))
    own.add_argument("--manifest", type=Path, default=Path("ml/data/manifests/own_memes.sha256"))
```

and in the dispatch:

```python
    if a.cmd == "own":
        ann_a, ann_b = read_annotations(a.a), read_annotations(a.b)
        print("kappa per label:", {k: round(v, 3) for k, v in meme_kappa(ann_a, ann_b).items()})
        recs, unresolved = merge_annotations(ann_a, ann_b, read_adjudicated(a.disagreements))
        if unresolved:
            write_disagreements(a.disagreements, ann_a, ann_b, unresolved)
            raise SystemExit(f"{len(unresolved)} disagreements: fill 'final' in {a.disagreements}")
        recs = split_memes(recs)
        write_memes(a.out, recs)
        print(f"{len(recs)} records, manifest {write_meme_manifest(a.manifest, recs)[:12]}")
```

- [x] **Step 4: Write the guideline** `ml/moderation_ml/label/meme_guideline.md`:

```markdown
# Labelling own memes

Labels and target groups follow `guideline.md` (text). These rules add what is specific to images.

## Collecting
- Only public pages and public posts. No private groups, no direct messages.
- Save the image file only (no usernames, no comments) as `data/raw/own_memes/img/NNNN.jpg`.
- Skip images that show an identifiable private person's face, and anything sexual involving minors (report it to the platform instead).
- Aim for 300–500 images; at least a third should be non-neutral.
- `data/` is git-ignored. Never commit images or CSVs.

## Labelling
- Each image is labelled by two people independently (`labels_a.csv`, `labels_b.csv`). Annotator A also types the text in the image into `text` (Urdu in Urdu script, Roman Urdu as written).
- Judge the image and its text together: a harmless sentence over a picture that mocks a religion is `hate` with target `religion`.
- `harassment` needs a targeted individual (named, tagged or pictured); a group target is `hate`.
- When unsure, pick the milder label and write nothing else; disagreements are resolved by a third person in `disagreements.csv`.
- Agreement goal: Cohen's κ ≥ 0.70 per label (printed by `python -m moderation_ml.image.memes own`).
```

- [x] **Step 5: Run tests, lint, commit**

Run: `cd ml && pytest tests/test_memes.py -v && ruff check . && ruff format --check .`
Expected: PASS (5 tests)

```bash
git add ml/moderation_ml/image/memes.py ml/moderation_ml/label/meme_guideline.md ml/tests/test_memes.py
git commit -m "feat(ml): own-meme annotation merge, agreement, split and guideline"
```

## Track B — Training and evaluation

### Task 3: Fusion head and α tuning

**Files:**
- Create: `ml/moderation_ml/image/fusion.py`, `ml/tests/test_fusion.py`

**Interfaces:**
- Produces: `LABELS = ("hate","offensive","harassment","neutral")`, `NEUTRAL = 3`; `FusionHead(dim, hidden=512, n_labels=4, dropout=0.2)` with `forward(img, txt) -> logits` and attribute `net` (`nn.Sequential`: Linear(3·dim, hidden), ReLU, Dropout, Linear(hidden, n_labels)); `train_head(img, txt, y, *, epochs=30, lr=1e-3, batch=64, seed=SEED, hidden=512) -> FusionHead`; `head_proba(head, img, txt) -> np.ndarray (N,4)`; `fuse(text_p, head_p, has_text, alpha) -> np.ndarray`; `harm_score(p) -> np.ndarray` (= 1 − p_neutral); `tune_alpha(text_p, head_p, has_text, y) -> float` (ties → closest to 0.5); `proba_matrix(dicts) -> np.ndarray`.

- [x] **Step 1: Write the failing test** `ml/tests/test_fusion.py`

```python
import numpy as np

from moderation_ml.image.fusion import (
    LABELS,
    fuse,
    harm_score,
    head_proba,
    proba_matrix,
    train_head,
    tune_alpha,
)


def _data(n=400, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    centers = rng.normal(size=(4, dim)) * 3
    img = centers[y] + rng.normal(size=(n, dim))
    txt = rng.normal(size=(n, dim))
    return img.astype(np.float32), txt.astype(np.float32), y


def test_head_learns_separable_classes():
    img, txt, y = _data()
    head = train_head(img[:300], txt[:300], y[:300], epochs=40)
    p = head_proba(head, img[300:], txt[300:])
    assert p.shape == (100, 4)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)
    assert (p.argmax(1) == y[300:]).mean() > 0.9


def test_fuse_uses_head_only_without_text():
    t = np.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
    h = np.array([[0, 0, 0, 1.0], [0, 0, 0, 1.0]])
    out = fuse(t, h, np.array([True, False]), alpha=0.5)
    np.testing.assert_allclose(out[0], [0.5, 0, 0, 0.5])
    np.testing.assert_allclose(out[1], [0, 0, 0, 1.0])
    np.testing.assert_allclose(harm_score(out), [0.5, 0.0])


def test_tune_alpha_prefers_the_informative_branch():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200) * 3  # 0 = hate, 3 = neutral
    perfect = np.zeros((200, 4))
    perfect[np.arange(200), y] = 1.0
    noise = rng.dirichlet(np.ones(4), 200)
    has = np.ones(200, bool)
    # Several alphas can reach AUROC 1.0; ties go to the one closest to 0.5.
    assert tune_alpha(perfect, noise, has, y) >= 0.5
    assert tune_alpha(noise, perfect, has, y) <= 0.5
    assert tune_alpha(perfect, perfect, has, y) == 0.5


def test_proba_matrix_orders_labels():
    m = proba_matrix([{"neutral": 0.7, "hate": 0.1, "offensive": 0.1, "harassment": 0.1}])
    assert LABELS == ("hate", "offensive", "harassment", "neutral")
    np.testing.assert_allclose(m, [[0.1, 0.1, 0.1, 0.7]])
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && pytest tests/test_fusion.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.image.fusion'`

- [x] **Step 3: Implement** `ml/moderation_ml/image/fusion.py`

```python
"""Fusion head over frozen CLIP embeddings, and late fusion with the text detector."""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from moderation_ml.data.split import SEED

LABELS = ("hate", "offensive", "harassment", "neutral")
NEUTRAL = LABELS.index("neutral")


class FusionHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 512, n_labels: int = 4, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_labels)
        )

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([img, txt, img * txt], dim=-1))


def train_head(
    img: np.ndarray,
    txt: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 30,
    lr: float = 1e-3,
    batch: int = 64,
    seed: int = SEED,
    hidden: int = 512,
) -> FusionHead:
    torch.manual_seed(seed)
    head = FusionHead(img.shape[1], hidden=hidden)
    counts = np.bincount(y, minlength=len(LABELS)).astype(np.float32)
    # Inverse-frequency weights for classes present; absent classes never occur in a batch.
    weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / len(LABELS), 1.0)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    ti, tt, ty = torch.tensor(img), torch.tensor(txt), torch.tensor(y, dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    head.train()
    for _ in range(epochs):
        order = torch.randperm(len(ty), generator=gen)
        for s in range(0, len(ty), batch):
            idx = order[s : s + batch]
            opt.zero_grad()
            loss_fn(head(ti[idx], tt[idx]), ty[idx]).backward()
            opt.step()
    head.eval()
    return head


def head_proba(head: FusionHead, img: np.ndarray, txt: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        logits = head(torch.tensor(img), torch.tensor(txt))
    return torch.softmax(logits, dim=-1).numpy()


def fuse(text_p: np.ndarray, head_p: np.ndarray, has_text: np.ndarray, alpha: float) -> np.ndarray:
    """alpha·text + (1−alpha)·head; rows without any text use the head alone."""
    a = np.where(has_text, alpha, 0.0)[:, None]
    return a * text_p + (1 - a) * head_p


def harm_score(p: np.ndarray) -> np.ndarray:
    return 1.0 - p[:, NEUTRAL]


def tune_alpha(text_p, head_p, has_text, y: np.ndarray) -> float:
    """Grid 0.0–1.0 (step 0.1) maximising AUROC; ties go to the alpha closest to 0.5."""
    harmful = (np.asarray(y) != NEUTRAL).astype(int)
    scored = []
    for alpha in np.round(np.linspace(0, 1, 11), 2):
        auc = roc_auc_score(harmful, harm_score(fuse(text_p, head_p, has_text, alpha)))
        scored.append((-round(auc, 9), abs(alpha - 0.5), float(alpha)))
    return min(scored)[2]


def proba_matrix(dicts: list[dict[str, float]]) -> np.ndarray:
    return np.array([[d[label] for label in LABELS] for d in dicts], dtype=np.float32)
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && pytest tests/test_fusion.py -v`
Expected: PASS (4 tests)

- [x] **Step 5: Commit**

```bash
git add ml/moderation_ml/image/fusion.py ml/tests/test_fusion.py
git commit -m "feat(ml): CLIP fusion head and alpha tuning"
```

### Task 4: Frozen CLIP encoder with embedding cache

**Files:**
- Create: `ml/moderation_ml/image/clip_embed.py`, `ml/tests/test_clip_embed.py`

**Interfaces:**
- Consumes: `MemeRecord` (Task 1).
- Produces: `ClipEncoder(model, image_processor, tokenizer)` with `encode_images(list[PIL.Image]) -> np.ndarray (N, D)` and `encode_texts(list[str]) -> np.ndarray (N, D)` (both L2-normalised, float32), `save(out_dir)`, classmethod `from_pretrained(name_or_dir)`; `embed_records(recs, data_root, encoder, batch=32, cache=None) -> tuple[np.ndarray, np.ndarray]`.

- [x] **Step 1: Write the failing test** `ml/tests/test_clip_embed.py`

```python
import numpy as np
import torch
from PIL import Image
from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel

from moderation_ml.image.clip_embed import ClipEncoder, embed_records
from moderation_ml.image.memes import MemeRecord


class _Tok:
    """Stands in for CLIPTokenizerFast (no vocab files needed offline)."""

    def __call__(self, texts, **kw):
        ids = torch.tensor([[1 + (len(t) % 90), 2, 3] for t in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def tiny_encoder() -> ClipEncoder:
    torch.manual_seed(0)
    cfg = CLIPConfig(
        text_config={"vocab_size": 99, "hidden_size": 32, "intermediate_size": 37,
                     "num_hidden_layers": 2, "num_attention_heads": 4,
                     "max_position_embeddings": 77},
        vision_config={"hidden_size": 32, "intermediate_size": 37, "num_hidden_layers": 2,
                       "num_attention_heads": 4, "image_size": 32, "patch_size": 8},
        projection_dim=16,
    )
    proc = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
    return ClipEncoder(CLIPModel(cfg).eval(), proc, _Tok())


def test_encoder_shapes_and_norm():
    enc = tiny_encoder()
    imgs = [Image.new("RGB", (40, 30), c) for c in ("red", "blue")]
    e_img = enc.encode_images(imgs)
    e_txt = enc.encode_texts(["hello", ""])
    assert e_img.shape == (2, 16) and e_txt.shape == (2, 16)
    assert e_img.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(e_img, axis=1), 1.0, atol=1e-5)


def test_embed_records_uses_cache(tmp_path):
    (tmp_path / "d").mkdir()
    recs = []
    for i, c in enumerate(["red", "green", "blue"]):
        Image.new("RGB", (32, 32), c).save(tmp_path / "d" / f"{i}.png")
        recs.append(MemeRecord(id=f"d:{i}", dataset="d", image=f"d/{i}.png", text=c,
                               label="neutral"))
    enc = tiny_encoder()
    cache = tmp_path / "emb.npz"
    img, txt = embed_records(recs, tmp_path, enc, batch=2, cache=cache)
    assert img.shape == (3, 16) and cache.exists()

    class Boom:
        def encode_images(self, _):
            raise AssertionError("cache not used")

        encode_texts = encode_images

    img2, txt2 = embed_records(recs, tmp_path, Boom(), cache=cache)
    np.testing.assert_array_equal(img, img2)
    np.testing.assert_array_equal(txt, txt2)
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && pytest tests/test_clip_embed.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.image.clip_embed'`

- [x] **Step 3: Implement** `ml/moderation_ml/image/clip_embed.py`

```python
"""Frozen CLIP image/text embeddings for meme records, cached to .npz."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from moderation_ml.image.memes import MemeRecord


def _features(out) -> torch.Tensor:
    # transformers versions differ: get_*_features returns a tensor or an output object.
    if isinstance(out, torch.Tensor):
        return out
    for name in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, name, None)
        if v is not None:
            return v
    raise TypeError(f"unexpected CLIP output {type(out).__name__}")


def _norm(t: torch.Tensor) -> np.ndarray:
    return torch.nn.functional.normalize(t, dim=-1).float().numpy()


class ClipEncoder:
    def __init__(self, model, image_processor, tokenizer) -> None:
        self.model = model.eval()
        self.proc = image_processor
        self.tok = tokenizer

    @classmethod
    def from_pretrained(cls, name_or_dir: str | Path) -> "ClipEncoder":
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

        return cls(
            CLIPModel.from_pretrained(name_or_dir),
            CLIPImageProcessor.from_pretrained(name_or_dir),
            CLIPTokenizerFast.from_pretrained(name_or_dir),
        )

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        px = self.proc(images=images, return_tensors="pt")["pixel_values"]
        with torch.no_grad():
            return _norm(_features(self.model.get_image_features(pixel_values=px)))

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        with torch.no_grad():
            return _norm(
                _features(
                    self.model.get_text_features(
                        input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                    )
                )
            )

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir)
        self.proc.save_pretrained(out_dir)
        self.tok.save_pretrained(out_dir)


def embed_records(
    recs: list[MemeRecord], data_root: Path, encoder, batch: int = 32, cache: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.array([r.id for r in recs])
    if cache is not None and cache.exists():
        z = np.load(cache, allow_pickle=False)
        if np.array_equal(z["ids"], ids):
            return z["img"], z["txt"]
    imgs, txts = [], []
    for s in range(0, len(recs), batch):
        chunk = recs[s : s + batch]
        images = [Image.open(data_root / r.image).convert("RGB") for r in chunk]
        imgs.append(encoder.encode_images(images))
        txts.append(encoder.encode_texts([r.text for r in chunk]))
    img, txt = np.concatenate(imgs), np.concatenate(txts)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, ids=ids, img=img, txt=txt)
    return img, txt
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && pytest tests/test_clip_embed.py -v`
Expected: PASS (2 tests). If `get_image_features` returns a new output type, `_features` handles it; if the shape assertion fails, print `type(out)` and extend `_features`.

- [x] **Step 5: Commit**

```bash
git add ml/moderation_ml/image/clip_embed.py ml/tests/test_clip_embed.py
git commit -m "feat(ml): frozen CLIP encoder with embedding cache"
```

### Task 5: `finetune_meme.py` — build the image artifact

**Files:**
- Create: `ml/moderation_ml/train/finetune_meme.py`, `ml/tests/test_finetune_meme.py`
- Modify: `docs/spec/07-image-detector.md` (α tuning note)

**Interfaces:**
- Consumes: `read_memes`, `MemeRecord` (Task 1); `train_head`, `head_proba`, `tune_alpha`, `proba_matrix`, `LABELS` (Task 3); `ClipEncoder`, `embed_records` (Task 4); `OnnxPredictor(d).predict_proba(texts)` from `moderation_ml.export.onnx_predictor`.
- Produces: `build_artifact(records, data_root, encoder, text_proba, out_dir, *, epochs=30, holdout=0.1, seed=SEED, cache=None) -> dict` writing `out_dir/{fusion_head.pt, config.json, labels.json, clip/}`. `config.json` keys: `dim, hidden, alpha, labels, ocr_langs, ocr_max_side, clip_size, n_train`. `text_proba: Callable[[list[str]], list[dict[str, float]]]`.

- [x] **Step 1: Write the failing test** `ml/tests/test_finetune_meme.py`

```python
import hashlib
import json

import numpy as np
from PIL import Image

from moderation_ml.image.memes import MemeRecord
from moderation_ml.train.finetune_meme import build_artifact


class FakeEncoder:
    def _vec(self, key: str) -> np.ndarray:
        rng = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))
        v = rng.normal(size=8).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode_images(self, images):
        return np.stack([self._vec(str(im.getpixel((0, 0)))) for im in images])

    def encode_texts(self, texts):
        # Same vector for every text: the vision head cannot read the label from the text,
        # so only the text branch (fake_text_proba) is informative and alpha must lean to it.
        return np.stack([self._vec("const") for _ in texts])

    def save(self, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text("{}")


def fake_text_proba(texts):
    return [
        {"hate": 0.9, "offensive": 0.03, "harassment": 0.02, "neutral": 0.05}
        if "bad" in t
        else {"hate": 0.05, "offensive": 0.03, "harassment": 0.02, "neutral": 0.9}
        for t in texts
    ]


def test_build_artifact(tmp_path):
    (tmp_path / "raw" / "d").mkdir(parents=True)
    recs = []
    for i in range(60):
        hateful = i % 2 == 0
        Image.new("RGB", (16, 16), (i, 0, 0)).save(tmp_path / "raw" / "d" / f"{i}.png")
        recs.append(MemeRecord(
            id=f"d:{i}", dataset="d", image=f"d/{i}.png",
            text=("bad words" if hateful else "nice day") if i % 5 else "",
            label="hate" if hateful else "neutral", split="train",
        ))
    out = tmp_path / "artifact"
    cfg = build_artifact(recs, tmp_path / "raw", FakeEncoder(), fake_text_proba, out, epochs=5)
    assert (out / "fusion_head.pt").exists() and (out / "clip" / "config.json").exists()
    saved = json.loads((out / "config.json").read_text())
    assert saved == cfg
    assert 0.0 <= cfg["alpha"] <= 1.0 and cfg["alpha"] >= 0.5  # text is informative here
    assert cfg["dim"] == 8 and cfg["n_train"] == 60
    assert json.loads((out / "labels.json").read_text()) == [
        "hate", "offensive", "harassment", "neutral"]
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && pytest tests/test_finetune_meme.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.train.finetune_meme'`

- [x] **Step 3: Implement** `ml/moderation_ml/train/finetune_meme.py`

```python
"""Train the meme fusion head on frozen CLIP embeddings and write artifacts/image/.

CPU is enough: CLIP is only run forward once per image (cached), the head is a small MLP.
"""

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from moderation_ml.data.split import SEED
from moderation_ml.image.clip_embed import ClipEncoder, embed_records
from moderation_ml.image.fusion import LABELS, head_proba, proba_matrix, train_head, tune_alpha
from moderation_ml.image.memes import MemeRecord, read_memes

TextProba = Callable[[list[str]], list[dict[str, float]]]


def _text_probs(texts: list[str], text_proba: TextProba) -> tuple[np.ndarray, np.ndarray]:
    has = np.array([bool(t.strip()) for t in texts])
    probs = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    idx = np.flatnonzero(has)
    if len(idx):
        probs[idx] = proba_matrix(text_proba([texts[i] for i in idx]))
    return probs, has


def build_artifact(
    records: list[MemeRecord],
    data_root: Path,
    encoder,
    text_proba: TextProba,
    out_dir: Path,
    *,
    epochs: int = 30,
    holdout: float = 0.1,
    seed: int = SEED,
    hidden: int = 512,
    cache: Path | None = None,
) -> dict:
    train = [r for r in records if r.split == "train"]
    img, txt = embed_records(train, data_root, encoder, cache=cache)
    y = np.array([LABELS.index(r.label) for r in train])

    # DECISION: alpha is tuned on a hold-out of train, so dev-seen AUROC is not tuned on itself.
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    n_hold = max(1, int(len(train) * holdout))
    hold, fit = np.array(order[:n_hold]), np.array(order[n_hold:])
    head = train_head(img[fit], txt[fit], y[fit], epochs=epochs, seed=seed, hidden=hidden)
    tp, has = _text_probs([train[i].text for i in hold], text_proba)
    hp = head_proba(head, img[hold], txt[hold])
    alpha = tune_alpha(tp, hp, has, y[hold]) if len(set(y[hold] == 3)) > 1 else 0.5

    head = train_head(img, txt, y, epochs=epochs, seed=seed, hidden=hidden)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), out_dir / "fusion_head.pt")
    encoder.save(out_dir / "clip")
    cfg = {
        "dim": int(img.shape[1]),
        "hidden": hidden,
        "alpha": alpha,
        "labels": list(LABELS),
        "ocr_langs": ["ur", "en"],
        "ocr_max_side": 1024,
        "clip_size": 224,
        "n_train": len(train),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (out_dir / "labels.json").write_text(json.dumps(list(LABELS)))
    return cfg


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--memes", type=Path, nargs="+", required=True, help="meme .jsonl files")
    p.add_argument("--data-root", type=Path, default=Path("data/raw"))
    p.add_argument("--text-artifact", type=Path, default=Path("data/artifacts/text"))
    p.add_argument("--clip", default="openai/clip-vit-base-patch32")
    p.add_argument("--out", type=Path, default=Path("data/artifacts/image"))
    p.add_argument("--cache", type=Path, default=Path("data/processed/memes/emb_train.npz"))
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args(argv)
    from moderation_ml.export.onnx_predictor import OnnxPredictor

    recs = [r for f in a.memes for r in read_memes(f)]
    text = OnnxPredictor(a.text_artifact)
    cfg = build_artifact(
        recs, a.data_root, ClipEncoder.from_pretrained(a.clip), text.predict_proba, a.out,
        epochs=a.epochs, cache=a.cache,
    )
    print(json.dumps(cfg))


if __name__ == "__main__":
    main()
```

- [x] **Step 4: Run test to verify it passes**

Run: `cd ml && pytest tests/test_finetune_meme.py -v`
Expected: PASS

- [x] **Step 5: Spec note** — in `docs/spec/07-image-detector.md` step 5 (Fusion), append: `<!-- added during Phase 5 --> α is tuned on a 10 % hold-out of the training split (grid 0.0–1.0, step 0.1, maximising AUROC of harmful-vs-neutral); images with no text and no caption use the vision head alone.`

- [x] **Step 6: Commit**

```bash
git add ml/moderation_ml/train/finetune_meme.py ml/tests/test_finetune_meme.py docs/spec/07-image-detector.md
git commit -m "feat(ml): build the image artifact (fusion head, alpha, CLIP weights)"
```

### Task 6: Image evaluation and version string

**Files:**
- Create: `ml/moderation_ml/image/predictor.py`, `ml/moderation_ml/eval/evaluate_image.py`, `ml/tests/test_evaluate_image.py`
- Modify: `ml/moderation_ml/export/register.py` (`make_version` detector parameter), `docs/spec/07-image-detector.md` (evaluation note)

**Interfaces:**
- Consumes: Tasks 1, 3, 4, 5.
- Produces: `MemePredictor(artifact_dir, encoder, text_proba)` with `predict_proba(recs, data_root, cache=None) -> np.ndarray`; `auroc(y, p) -> float | None`; `compute_image_metrics(recs, probs) -> dict` (`overall` and `per_dataset`, each `{n, accuracy, macro_f1, auroc}`); `word_accuracy(ref, hyp) -> float`; `make_version(backbone, metrics_path, manifests_dir, detector="text") -> str` (adds `"openai/clip-vit-base-patch32": "clip"`).

- [x] **Step 1: Write the failing test** `ml/tests/test_evaluate_image.py`

```python
from pathlib import Path

import numpy as np

from moderation_ml.eval.evaluate_image import auroc, compute_image_metrics, word_accuracy
from moderation_ml.export.register import make_version
from moderation_ml.image.memes import MemeRecord


def _rec(i, ds, label):
    return MemeRecord(id=f"{ds}:{i}", dataset=ds, image=f"{ds}/{i}.png", label=label, split="dev")


def test_metrics_per_dataset():
    recs = [_rec(0, "a", "hate"), _rec(1, "a", "neutral"), _rec(2, "b", "offensive"),
            _rec(3, "b", "neutral")]
    probs = np.array([
        [0.8, 0.1, 0.0, 0.1],
        [0.1, 0.1, 0.0, 0.8],
        [0.2, 0.6, 0.0, 0.2],
        [0.6, 0.1, 0.0, 0.3],  # wrong: neutral predicted as hate
    ])
    m = compute_image_metrics(recs, probs)
    assert m["per_dataset"]["a"]["auroc"] == 1.0
    assert m["per_dataset"]["a"]["accuracy"] == 1.0
    assert m["per_dataset"]["b"]["accuracy"] == 0.5
    assert m["overall"]["n"] == 4


def test_auroc_single_class_is_none():
    assert auroc(np.array([1, 1]), np.array([0.2, 0.9])) is None


def test_word_accuracy():
    assert word_accuracy("یہ لوگ برے ہیں", "یہ لوگ ہیں") == 0.75
    assert word_accuracy("", "anything") == 1.0


def test_image_version(tmp_path: Path):
    (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "m").mkdir()
    v = make_version("openai/clip-vit-base-patch32", tmp_path / "metrics.json", tmp_path / "m",
                     detector="image")
    assert v.startswith("image-clip-")
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd ml && pytest tests/test_evaluate_image.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_ml.eval.evaluate_image'`

- [x] **Step 3: Implement**

`ml/moderation_ml/export/register.py` — change `_SHORT` and `make_version`:

```python
_SHORT = {
    "xlm-roberta-base": "xlmr",
    "google/muril-base-cased": "muril",
    "openai/clip-vit-base-patch32": "clip",
}


def make_version(
    backbone: str, metrics_path: Path, manifests_dir: Path, detector: str = "text"
) -> str:
    h = hashlib.sha256(metrics_path.read_bytes())
    for m in sorted(manifests_dir.glob("*.sha256")):
        h.update(m.read_bytes())
    short = _SHORT.get(backbone, "model")
    return f"{detector}-{short}-{datetime.now(UTC):%Y.%m.%d}-{h.hexdigest()[:4]}"
```

`ml/moderation_ml/image/predictor.py`:

```python
"""Fused meme probabilities from an artifacts/image directory (evaluation side)."""

import json
from pathlib import Path

import numpy as np
import torch

from moderation_ml.image.clip_embed import embed_records
from moderation_ml.image.fusion import FusionHead, fuse, head_proba, proba_matrix
from moderation_ml.image.memes import MemeRecord


class MemePredictor:
    def __init__(self, artifact: Path, encoder, text_proba) -> None:
        self.cfg = json.loads((artifact / "config.json").read_text())
        self.head = FusionHead(self.cfg["dim"], hidden=self.cfg["hidden"])
        self.head.load_state_dict(torch.load(artifact / "fusion_head.pt", weights_only=True))
        self.head.eval()
        self.encoder, self.text_proba = encoder, text_proba

    def predict_proba(
        self, recs: list[MemeRecord], data_root: Path, cache: Path | None = None
    ) -> np.ndarray:
        img, txt = embed_records(recs, data_root, self.encoder, cache=cache)
        hp = head_proba(self.head, img, txt)
        texts = [r.text for r in recs]
        has = np.array([bool(t.strip()) for t in texts])
        tp = np.zeros_like(hp)
        idx = np.flatnonzero(has)
        if len(idx):
            tp[idx] = proba_matrix(self.text_proba([texts[i] for i in idx]))
        return fuse(tp, hp, has, self.cfg["alpha"])
```

`ml/moderation_ml/eval/evaluate_image.py`:

```python
"""Meme metrics: AUROC (harmful vs neutral), macro-F1, accuracy; OCR word accuracy."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from moderation_ml.image.fusion import LABELS, NEUTRAL, harm_score
from moderation_ml.image.memes import MemeRecord, read_memes


def auroc(y_harm: np.ndarray, score: np.ndarray) -> float | None:
    if len(set(y_harm.tolist())) < 2:
        return None
    return float(roc_auc_score(y_harm, score))


def _block(y: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(1)
    present = sorted(set(y.tolist()))
    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "auroc": auroc((y != NEUTRAL).astype(int), harm_score(probs)),
    }


def compute_image_metrics(recs: list[MemeRecord], probs: np.ndarray) -> dict:
    y = np.array([LABELS.index(r.label) for r in recs])
    by_ds: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_ds[r.dataset].append(i)
    return {
        "overall": _block(y, probs),
        "per_dataset": {ds: _block(y[idx], probs[idx]) for ds, idx in sorted(by_ds.items())},
    }


def word_accuracy(ref: str, hyp: str) -> float:
    """Share of reference words that OCR found (multiset match, order ignored)."""
    ref_words = ref.split()
    if not ref_words:
        return 1.0
    found = Counter(hyp.split())
    hit = 0
    for w in ref_words:
        if found[w] > 0:
            found[w] -= 1
            hit += 1
    return hit / len(ref_words)


def ocr_word_accuracy(sample_csv: Path, data_root: Path, read_text) -> dict:
    """sample_csv: file,reference (hand-checked text in the image). read_text(path) -> str."""
    scores = []
    with open(sample_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            scores.append(word_accuracy(row["reference"], read_text(data_root / row["file"])))
    return {"n": len(scores), "word_accuracy": float(np.mean(scores)) if scores else None}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact", type=Path, default=Path("data/artifacts/image"))
    p.add_argument("--text-artifact", type=Path, default=Path("data/artifacts/text"))
    p.add_argument("--memes", type=Path, nargs="+", required=True)
    p.add_argument("--data-root", type=Path, default=Path("data/raw"))
    p.add_argument("--splits", default="dev,test")
    p.add_argument("--ocr-sample", type=Path, help="CSV file,reference for Urdu OCR accuracy")
    p.add_argument("--manifests", type=Path, default=Path("ml/data/manifests"))
    a = p.parse_args(argv)
    from moderation_ml.export.onnx_predictor import OnnxPredictor
    from moderation_ml.export.register import make_version
    from moderation_ml.image.clip_embed import ClipEncoder
    from moderation_ml.image.predictor import MemePredictor

    pred = MemePredictor(
        a.artifact,
        ClipEncoder.from_pretrained(a.artifact / "clip"),
        OnnxPredictor(a.text_artifact).predict_proba,
    )
    out: dict = {"config": pred.cfg}
    recs_all = [r for f in a.memes for r in read_memes(f)]
    for split in a.splits.split(","):
        recs = [r for r in recs_all if r.split == split]
        if recs:
            out[split] = compute_image_metrics(recs, pred.predict_proba(recs, a.data_root))
    if a.ocr_sample:
        import easyocr

        reader = easyocr.Reader(pred.cfg["ocr_langs"], gpu=False)
        out["ocr_urdu"] = ocr_word_accuracy(
            a.ocr_sample, a.data_root, lambda p: " ".join(reader.readtext(str(p), detail=0))
        )
    (a.artifact / "metrics.json").write_text(json.dumps(out, indent=2))
    version = make_version(
        "openai/clip-vit-base-patch32", a.artifact / "metrics.json", a.manifests, detector="image"
    )
    (a.artifact / "version.txt").write_text(version + "\n")
    print(version, json.dumps({k: v for k, v in out.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
```

- [x] **Step 4: Run tests** — `cd ml && pytest -q` (all ml tests, including the existing text `make_version` callers, which keep the default `detector="text"`)
Expected: PASS

- [x] **Step 5: Spec note** — in `docs/spec/07-image-detector.md` under Evaluation, append: `<!-- added during Phase 5 --> Classification metrics use each dataset's provided meme text (Hateful Memes ships it; own memes are transcribed by annotator A), so they measure the model, not OCR. OCR is measured separately as word accuracy on the hand-checked Urdu sample (`--ocr-sample`). Serving latency is measured in the API (Task 11 bench, Task 15).`

- [x] **Step 6: Commit**

```bash
git add ml/moderation_ml/image/predictor.py ml/moderation_ml/eval/evaluate_image.py ml/moderation_ml/export/register.py ml/tests/test_evaluate_image.py docs/spec/07-image-detector.md
git commit -m "feat(ml): image evaluation (AUROC, macro-F1, OCR word accuracy) and image version string"
```

### Task 7: Run data preparation, training and evaluation (owner + agent)

No new code. Produces the artifact and the numbers for the report. Run from the repo root on the laptop (CPU). Caches live on `D:` as set up in Phase 1.

- [ ] **Step 1 (owner): get Hateful Memes.** (Files are in place from Hugging Face copies; licence acceptance is still to be confirmed by the owner.) Accept the dataset licence on the page you download it from and place the release as `data/raw/hateful_memes/{img/, train.jsonl, dev_seen.jsonl, test_seen.jsonl}`. Do not commit anything under `data/`.
- [x] **Step 2: unify.** `python -m moderation_ml.image.memes hateful` → expect about 8,500 train, 500 dev, 1,000 test records (exact counts depend on the release). Commit `ml/data/manifests/hateful_memes.sha256`.
- [ ] **Step 3 (owner + second annotator): own memes.** Follow `ml/moderation_ml/label/meme_guideline.md`; produce `data/raw/own_memes/{img/, labels_a.csv, labels_b.csv}`. Run `python -m moderation_ml.image.memes own`; resolve `disagreements.csv` until it exits 0. Record κ per label. Commit `ml/data/manifests/own_memes.sha256`. (If own memes are not ready yet, continue with Hateful Memes only and re-run Steps 4–5 later.)
- [x] **Step 4: train.**
  ```bash
  python -m moderation_ml.train.finetune_meme --memes data/processed/memes/hateful_memes.jsonl data/processed/memes/own_memes.jsonl
  ```
  Expected: prints the config with `alpha`; writes `data/artifacts/image/`. First run downloads CLIP (~600 MB) and embeds ~9,000 images (tens of minutes on CPU; cached afterwards).
- [x] **Step 5: evaluate.**
  ```bash
  python -m moderation_ml.eval.evaluate_image --memes data/processed/memes/hateful_memes.jsonl data/processed/memes/own_memes.jsonl --ocr-sample data/raw/own_memes/ocr_sample.csv
  ```
  (`ocr_sample.csv`: 100 Urdu-script images, columns `file,reference`, hand-checked.) Expected: writes `metrics.json` and `version.txt` (`image-clip-…`). Exit check: `dev.per_dataset.hateful_memes.auroc ≥ 0.75`.
- [x] **Step 6: upload.** `hf upload Aynkhn/moderation-artifacts data/artifacts/image image --repo-type model` (private repo, same as text).
- [x] **Step 7: report.** Create `docs/phase-reports/phase5.md` with: dataset counts, κ per label, α, metrics table (AUROC, macro-F1, accuracy per dataset and split), Urdu OCR word accuracy, version. Commit it with the manifests:
  ```bash
  git add ml/data/manifests/hateful_memes.sha256 ml/data/manifests/own_memes.sha256 docs/phase-reports/phase5.md
  git commit -m "docs: Phase 5 meme dataset manifests and first image model metrics"
  ```
- If AUROC < 0.75: try in order `--epochs 60`, `hidden=1024`, then `openai/clip-vit-large-patch14` (re-check latency in Task 15 before adopting it); record every attempt in the report.

## Track C — Serving in the API

### Task 8: Torch-free image helpers

**Files:**
- Create: `apps/api/moderation_api/detectors/image_utils.py`, `apps/api/tests/test_image_utils.py`

**Interfaces:**
- Consumes: `LABELS`, `Region`, `Span` from `moderation_api.detectors.base`.
- Produces: `sniff_image_type(data: bytes) -> str | None` (`"png"|"jpeg"|"webp"`); `class InvalidImage(ValueError)`; `fuse_scores(text: dict | None, head: dict, alpha: float) -> dict[str, float]`; `@dataclass OcrWord(text, x, y, w, h, conf)` (fractions of image size); `join_text(words, caption) -> tuple[str, list[tuple[int, int]]]` (offsets of each word in the joined text); `regions_for_spans(words, offsets, spans, max_regions=3) -> list[Region]`; `cam_to_regions(cam: np.ndarray, threshold=0.6, max_regions=3) -> list[Region]`.

- [x] **Step 1: Write the failing test** `apps/api/tests/test_image_utils.py`

```python
import numpy as np
import pytest

from moderation_api.detectors.base import Span
from moderation_api.detectors.image_utils import (
    OcrWord,
    cam_to_regions,
    fuse_scores,
    join_text,
    regions_for_spans,
    sniff_image_type,
)


@pytest.mark.parametrize(
    "head,kind",
    [
        (b"\x89PNG\r\n\x1a\n" + b"0" * 8, "png"),
        (b"\xff\xd8\xff\xe0" + b"0" * 8, "jpeg"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "webp"),
        (b"GIF89a" + b"0" * 8, None),
        (b"", None),
    ],
)
def test_sniff(head, kind):
    assert sniff_image_type(head) == kind


def test_fuse_scores():
    head = {"hate": 0.2, "offensive": 0.2, "harassment": 0.2, "neutral": 0.4}
    text = {"hate": 0.6, "offensive": 0.0, "harassment": 0.0, "neutral": 0.4}
    out = fuse_scores(text, head, 0.5)
    assert out["hate"] == pytest.approx(0.4)
    assert sum(out.values()) == pytest.approx(1.0)
    assert fuse_scores(None, head, 0.5) == pytest.approx(head)


def test_join_text_and_span_regions():
    words = [OcrWord("you", 0.1, 0.1, 0.1, 0.05, 0.9), OcrWord("idiot", 0.3, 0.1, 0.2, 0.05, 0.9)]
    text, offsets = join_text(words, "look")
    assert text == "you idiot look"
    assert offsets == [(0, 3), (4, 9)]
    assert join_text([], "only caption") == ("only caption", [])
    regions = regions_for_spans(words, offsets, [Span(start=4, end=9, text="idiot", weight=0.8)])
    assert [(r.x, r.w, r.weight) for r in regions] == [(0.3, 0.2, 0.8)]


def test_cam_to_regions():
    cam = np.zeros((7, 7))
    cam[0:2, 0:2] = 1.0  # top-left blob
    cam[5, 5] = 0.7  # small blob bottom-right
    regions = cam_to_regions(cam, threshold=0.6)
    assert len(regions) == 2
    top = regions[0]
    assert (top.x, top.y) == (0.0, 0.0)
    assert top.w == pytest.approx(2 / 7) and top.h == pytest.approx(2 / 7)
    assert top.weight == pytest.approx(1.0)
    assert cam_to_regions(np.zeros((7, 7))) == []
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && pytest tests/test_image_utils.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moderation_api.detectors.image_utils'`

- [x] **Step 3: Implement** `apps/api/moderation_api/detectors/image_utils.py`

```python
"""Image helpers with no torch/PIL dependency, so the API and its tests run without them."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from moderation_api.detectors.base import LABELS, Region, Span


class InvalidImage(ValueError):
    pass


def sniff_image_type(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def fuse_scores(text: dict | None, head: dict, alpha: float) -> dict[str, float]:
    if text is None:
        mixed = {k: float(head[k]) for k in LABELS}
    else:
        mixed = {k: alpha * float(text[k]) + (1 - alpha) * float(head[k]) for k in LABELS}
    total = sum(mixed.values()) or 1.0
    return {k: v / total for k, v in mixed.items()}


@dataclass
class OcrWord:
    text: str
    x: float
    y: float
    w: float
    h: float
    conf: float


def join_text(words: list[OcrWord], caption: str | None) -> tuple[str, list[tuple[int, int]]]:
    """Text the text detector sees: OCR words, then the caption; offsets of each OCR word."""
    parts: list[str] = []
    offsets: list[tuple[int, int]] = []
    pos = 0
    for w in words:
        if parts:
            pos += 1
        offsets.append((pos, pos + len(w.text)))
        parts.append(w.text)
        pos += len(w.text)
    text = " ".join(parts)
    if caption:
        text = f"{text} {caption}" if text else caption
    return text, offsets


def regions_for_spans(
    words: list[OcrWord],
    offsets: list[tuple[int, int]],
    spans: list[Span],
    max_regions: int = 3,
) -> list[Region]:
    found: list[Region] = []
    for w, (s, e) in zip(words, offsets, strict=True):
        weight = max((sp.weight for sp in spans if sp.start < e and s < sp.end), default=None)
        if weight is not None:
            found.append(Region(x=w.x, y=w.y, w=w.w, h=w.h, weight=weight))
    return sorted(found, key=lambda r: -r.weight)[:max_regions]


def cam_to_regions(cam: np.ndarray, threshold: float = 0.6, max_regions: int = 3) -> list[Region]:
    cam = np.asarray(cam, dtype=float)
    peak = cam.max()
    if peak <= 0:
        return []
    cam = cam / peak
    rows, cols = cam.shape
    seen = np.zeros_like(cam, dtype=bool)
    regions: list[Region] = []
    for r0 in range(rows):
        for c0 in range(cols):
            if seen[r0, c0] or cam[r0, c0] < threshold:
                continue
            cells, queue = [], deque([(r0, c0)])
            seen[r0, c0] = True
            while queue:
                r, c = queue.popleft()
                cells.append((r, c))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and not seen[nr, nc]:
                        if cam[nr, nc] >= threshold:
                            seen[nr, nc] = True
                            queue.append((nr, nc))
            rs, cs = [p[0] for p in cells], [p[1] for p in cells]
            regions.append(
                Region(
                    x=min(cs) / cols,
                    y=min(rs) / rows,
                    w=(max(cs) - min(cs) + 1) / cols,
                    h=(max(rs) - min(rs) + 1) / rows,
                    weight=float(np.mean([cam[p] for p in cells])),
                )
            )
    return sorted(regions, key=lambda r: -r.weight)[:max_regions]
```

- [x] **Step 4: Run tests, lint, commit**

Run: `cd apps/api && pytest tests/test_image_utils.py -v && ruff check . && ruff format --check .`
Expected: PASS

```bash
git add apps/api/moderation_api/detectors/image_utils.py apps/api/tests/test_image_utils.py
git commit -m "feat(api): torch-free image helpers (type sniffing, fusion, OCR and Grad-CAM regions)"
```

### Task 9: Stub image detector and registry wiring

**Files:**
- Create: `apps/api/moderation_api/detectors/image_stub.py`
- Modify: `apps/api/moderation_api/detectors/registry.py`, `apps/api/tests/test_detectors.py`

**Interfaces:**
- Consumes: `DetectorInput.image`, `DetectorInput.caption`; settings `image_detector` (`none|stub|clip`).
- Produces: `StubImageDetector` (`name="image"`, `version="image-stub-0.0.1"`): label `hate` when the caption or the image bytes contain `stubhate` (case-insensitive), else `neutral`; on hate returns one span over the caption match, one region `{x:0.1,y:0.1,w:0.5,h:0.5,weight:1.0}`, method `"stub"`; `extra={"ocr_text": ""}`. Registry registers it under `"image"` when `IMAGE_DETECTOR=stub`; `none` registers nothing; unknown values raise `ValueError`.

- [x] **Step 1: Write the failing test** (append to `apps/api/tests/test_detectors.py`)

```python
import pytest

from moderation_api.detectors.base import DetectorInput
from moderation_api.detectors.registry import DetectorRegistry
from moderation_api.settings import Settings


def _registry(**kw) -> DetectorRegistry:
    r = DetectorRegistry(Settings(_env_file=None, text_detector="stub", **kw))
    r.load_all()
    return r


def test_image_stub_registered():
    r = _registry(image_detector="stub")
    assert r.health()["image"] == "ok"
    out = r.run("image", DetectorInput(image=b"\x89PNG", caption="so stubhate"), 5.0)
    assert out.label == "hate" and out.model_version == "image-stub-0.0.1"
    assert out.explanation.regions[0].w == 0.5
    assert out.explanation.spans[0].text == "stubhate"
    assert out.extra["ocr_text"] == ""
    neutral = r.run("image", DetectorInput(image=b"\x89PNG", caption="nice"), 5.0)
    assert neutral.label == "neutral"


def test_image_none_and_unknown():
    assert _registry(image_detector="none").health()["image"] == "missing"
    with pytest.raises(ValueError, match="IMAGE_DETECTOR"):
        _registry(image_detector="bogus")
```

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && pytest tests/test_detectors.py -v -k image`
Expected: FAIL (`image` is `missing`)

- [x] **Step 3: Implement**

`apps/api/moderation_api/detectors/image_stub.py`:

```python
import re

from moderation_api.detectors.base import (
    DetectorInput,
    DetectorOutput,
    Explanation,
    Region,
    Span,
)

_TRIGGER = re.compile("stubhate", re.IGNORECASE)


class StubImageDetector:
    """Deterministic image detector for tests and the console E2E suite."""

    name = "image"
    version = "image-stub-0.0.1"

    def __init__(self) -> None:
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def health(self) -> bool:
        return self._loaded

    def predict(self, inp: DetectorInput) -> DetectorOutput:
        caption = inp.caption or ""
        m = _TRIGGER.search(caption)
        hit = m is not None or b"stubhate" in (inp.image or b"").lower()
        if not hit:
            return DetectorOutput(
                label="neutral",
                scores={"hate": 0.01, "offensive": 0.01, "harassment": 0.01, "neutral": 0.97},
                explanation=Explanation(method="none", normalized_text=caption),
                model_version=self.version,
                extra={"ocr_text": ""},
            )
        spans = [Span(start=m.start(), end=m.end(), text=m.group(0), weight=1.0)] if m else []
        return DetectorOutput(
            label="hate",
            scores={"hate": 0.9, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1},
            target_groups=["other"],
            explanation=Explanation(
                method="stub",
                spans=spans,
                regions=[Region(x=0.1, y=0.1, w=0.5, h=0.5, weight=1.0)],
                normalized_text=caption,
            ),
            model_version=self.version,
            extra={"ocr_text": ""},
        )

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        return [self.predict(i) for i in inps]
```

In `registry.py`, replace the comment line `# image and thread detectors are registered in Phases 5 and 4.` with:

```python
        if s.image_detector == "stub":
            from moderation_api.detectors.image_stub import StubImageDetector

            img: Detector = StubImageDetector()
        elif s.image_detector == "none":
            img = None
        else:
            raise ValueError(f"unknown IMAGE_DETECTOR={s.image_detector!r}")
        if img is not None:
            img.load()
            self._detectors["image"] = img
        # the thread detector is registered in Phase 4.
```

- [x] **Step 4: Run tests, lint, commit**

Run: `cd apps/api && pytest -q && ruff check . && ruff format --check .`
Expected: PASS

```bash
git add apps/api/moderation_api/detectors/image_stub.py apps/api/moderation_api/detectors/registry.py apps/api/tests/test_detectors.py
git commit -m "feat(api): stub image detector behind IMAGE_DETECTOR"
```

### Task 10: `POST /v1/moderate/image`

**Files:**
- Modify: `apps/api/moderation_api/schemas/moderate.py`, `apps/api/moderation_api/routers/moderate.py`, `apps/api/moderation_api/services/logging.py`, `apps/api/moderation_api/services/explanations.py`, `docs/spec/02-api-contract.md`
- Test: `apps/api/tests/test_image_endpoint.py`

**Interfaces:**
- Consumes: `sniff_image_type`, `InvalidImage` (Task 8); registry `"image"` (Task 9); `normalize`, `decide`, `record_request`, `review_reason`, `sample_hit`, `complete_explanation`.
- Produces: `ImageModerationJson(image_base64: str, caption: str | None = Field(None, max_length=2000), language: str = "auto")`; `ImageModerationResponse` = `TextModerationResponse` fields + `ocr_text: str`; `record_request(..., input_hash: str | None = None)`; `complete_explanation(app, request_id, inp, out, detector="text")`. Detectors put OCR text in `out.extra["ocr_text"]`.

- [x] **Step 1: Write the failing test** `apps/api/tests/test_image_endpoint.py`

```python
import base64
import hashlib

import pytest

from moderation_api.db.models import RequestRecord

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@pytest.fixture
def settings(settings):
    settings.image_detector = "stub"
    return settings


def _post(client, auth, data=PNG, **fields):
    files = {"image": ("m.png", data, "image/png")}
    return client.post("/v1/moderate/image", files=files, data=fields, headers=auth)


def test_multipart_ok_and_logged(client, auth, db):
    r = _post(client, auth, caption="you stubhate", language="auto")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_version"] == "image-stub-0.0.1"
    assert body["decision"]["label"] == "hate"
    assert body["ocr_text"] == ""
    assert body["explanation"]["regions"][0]["w"] == 0.5
    assert body["language_detected"] == "en"
    row = db.get(RequestRecord, body["request_id"])
    assert row.endpoint == "image"
    assert row.input_hash == hashlib.sha256(PNG).hexdigest()


def test_json_base64_ok(client, auth):
    r = client.post(
        "/v1/moderate/image",
        json={"image_base64": base64.b64encode(PNG).decode(), "caption": "nice"},
        headers=auth,
    )
    assert r.status_code == 200
    assert r.json()["decision"]["label"] == "neutral"


def test_no_text_language_is_und(client, auth):
    assert _post(client, auth).json()["language_detected"] == "und"


def test_errors(client, auth, settings):
    assert _post(client, auth, data=b"GIF89a" + b"0" * 20).status_code == 415
    r = client.post("/v1/moderate/image", json={"image_base64": "%%%"}, headers=auth)
    assert r.status_code == 400
    assert _post(client, auth, caption="x" * 2001).status_code == 400
    assert _post(client, auth, language="fr").status_code == 422
    settings.max_image_bytes = 10
    assert _post(client, auth).status_code == 413
    assert client.post("/v1/moderate/image", files={"image": ("m.png", PNG)}).status_code == 401


def test_detector_missing_is_503(client, auth, app):
    app.state.registry._detectors.pop("image")
    r = _post(client, auth)
    assert r.status_code == 503
    assert r.json()["type"].endswith("detector_unavailable")
```

Note: the `settings` fixture override must run before `app` is built; `conftest.py`'s `app` fixture depends on `settings`, so overriding `settings` in this module is enough.

- [x] **Step 2: Run test to verify it fails**

Run: `cd apps/api && pytest tests/test_image_endpoint.py -v`
Expected: FAIL with 404 (route missing)

- [x] **Step 3: Implement**

`schemas/moderate.py` — add:

```python
class ImageModerationJson(BaseModel):
    image_base64: str
    caption: str | None = Field(default=None, max_length=2000)
    language: str = "auto"


class ImageModerationResponse(TextModerationResponse):
    ocr_text: str
```

`services/logging.py` — add parameter `input_hash: str | None = None` to `record_request` and use `input_hash=input_hash or hashlib.sha256(input_text.encode()).hexdigest(),`.

`services/explanations.py` — signature `complete_explanation(app, request_id, inp, out, detector: str = "text")` and call `app.state.registry.explain(detector, inp, out)`.

`routers/moderate.py` — add (new imports: `base64`, `binascii`, `hashlib`; `from fastapi.concurrency import run_in_threadpool`; `from pydantic import ValidationError`; `from moderation_api.detectors.image_utils import InvalidImage, sniff_image_type`; `from moderation_api.schemas.moderate import ImageModerationJson, ImageModerationResponse`; `from moderation_api.detectors.registry import DetectorTimeout`):

```python
async def _read_image_request(request: Request) -> tuple[bytes, str | None, str]:
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("image")
        if upload is None or isinstance(upload, str):
            raise ApiError(400, "validation_error", "multipart field 'image' is required")
        data = await upload.read()
        caption = form.get("caption") or None
        language = form.get("language") or "auto"
    else:
        try:
            body = ImageModerationJson.model_validate(await request.json())
        except (ValidationError, ValueError) as e:
            raise ApiError(400, "validation_error", "body must be multipart or JSON with image_base64") from e
        try:
            data = base64.b64decode(body.image_base64, validate=True)
        except (binascii.Error, ValueError) as e:
            raise ApiError(400, "validation_error", "image_base64 is not valid base64") from e
        caption, language = body.caption, body.language
    if caption is not None and len(caption) > 2000:
        raise ApiError(400, "validation_error", "caption exceeds 2000 characters")
    return data, caption, language


@router.post("/moderate/image", response_model=ImageModerationResponse)
async def moderate_image(
    request: Request,
    background: BackgroundTasks,
    key: ApiKeyContext = Depends(rate_limit),
    db: Session = Depends(get_db),
) -> ImageModerationResponse:
    data, caption, language = await _read_image_request(request)
    return await run_in_threadpool(
        _moderate_image, request, background, key, db, data, caption, language
    )


def _moderate_image(request, background, key, db, data, caption, language):
    settings = request.app.state.settings
    registry = request.app.state.registry
    t0 = perf_counter()
    request_id = request.state.request_id
    if len(data) > settings.max_image_bytes:
        raise ApiError(413, "payload_too_large", f"image exceeds {settings.max_image_bytes} bytes")
    if sniff_image_type(data) is None:
        raise ApiError(415, "unsupported_media_type", "image must be PNG, JPEG or WEBP")
    if language not in LANGUAGES:
        raise ApiError(422, "unsupported_language", "language must be one of auto, en, ur, ur-Latn")
    if not registry.has("image"):
        raise ApiError(503, "detector_unavailable", "image detector is not enabled")

    inp = DetectorInput(image=data, caption=caption, language=None if language == "auto" else language)
    try:
        out = registry.run("image", inp, settings.image_detector_timeout_s)
    except InvalidImage as e:
        raise ApiError(415, "unsupported_media_type", "could not decode the image") from e
    ocr_text = out.extra.get("ocr_text", "")
    text = " ".join(p for p in (ocr_text, caption) if p)
    if language != "auto":
        lang = language
    elif text.strip():
        lang = request.app.state.langid.detect(text)
    else:
        lang = "und"  # DECISION: nothing readable to identify
    normalized = normalize(text)
    sampled = sample_hit(request_id, settings.review_sample_rate)
    pol = decide(out.label, out.scores, out.target_groups, normalized, sample_hit=sampled)
    decision = Decision(
        label=out.label,
        scores=out.scores,
        confidence=out.scores[out.label],
        target_groups=out.target_groups,
        **pol.model_dump(),
    )
    latency_ms = int((perf_counter() - t0) * 1000)
    record_request(
        db,
        request_id=request_id,
        key=key,
        endpoint="image",
        language_requested=language,
        language_detected=lang,
        out=out,
        decision=decision,
        input_text=text,
        input_hash=hashlib.sha256(data).hexdigest(),
        context=None,
        latency_ms=latency_ms,
        reason=review_reason(decision, sampled),
    )
    if out.explanation.method == "pending":
        background.add_task(complete_explanation, request.app, request_id, inp, out, "image")
    return ImageModerationResponse(
        request_id=request_id,
        model_version=out.model_version,
        language_detected=lang,
        ocr_text=ocr_text,
        decision=decision,
        explanation=ExplanationOut(**out.explanation.model_dump()),
        latency_ms=latency_ms,
        created_at=_now_iso(),
    )
```

(`DetectorTimeout` is already mapped to 503 by `errors.register_error_handlers`.)

- [x] **Step 4: Spec notes** — in `docs/spec/02-api-contract.md`, under `POST /v1/moderate/image`, add:

```markdown
<!-- added during Phase 5 -->
- `explanation.method` is `"pending"` for flagged images; spans and regions arrive via `GET /v1/requests/{id}/explanation` (method `occlusion+gradcam`), as for text.
- `language_detected` is `"und"` when the image has no readable text and no caption.
- Images are not stored; `input_hash` is the SHA-256 of the image bytes.
- A file with a valid header that cannot be decoded is `415 unsupported_media_type`.
```

- [x] **Step 5: Run tests, lint, commit**

Run: `cd apps/api && pytest -q && ruff check . && ruff format --check .`
Expected: PASS (coverage stays ≥ 85 %)

```bash
git add apps/api/moderation_api apps/api/tests/test_image_endpoint.py docs/spec/02-api-contract.md
git commit -m "feat(api): POST /v1/moderate/image (multipart and base64 JSON)"
```

### Task 11: `ImageClipDetector` (easyocr + CLIP + fusion head, deferred Grad-CAM)

**Files:**
- Create: `apps/api/moderation_api/detectors/image_clip.py`, `apps/api/scripts/bench_image.py`, `apps/api/tests/test_image_clip.py`, `apps/api/tests/test_bench_image.py`
- Modify: `apps/api/moderation_api/detectors/registry.py` (`clip` branch), `apps/api/pyproject.toml` (`[image]` extra)

**Interfaces:**
- Consumes: Task 8 helpers; the text detector instance (`registry.get("text")`); artifact `config.json` keys from Task 5; `normalize`.
- Produces: `ImageClipDetector(path, text_detector, threads=2, defer_explanations=True, ocr=None)`; `ImageClipDetector.from_components(text_detector, clip, image_processor, tokenizer, head, cfg, version, ocr, defer_explanations=True)` (tests); `predict(inp)` with `extra = {"ocr_text", "text", "ocr_words", "offsets"}`; `explain(inp, out) -> Explanation` (method `occlusion+gradcam`); `percentiles(ms: list[float]) -> dict` in `scripts/bench_image.py`. OCR callable signature: `ocr(np.ndarray RGB) -> list[(box_points, text, conf)]` (easyocr's `readtext` output).

- [x] **Step 1: Add the extra** — in `apps/api/pyproject.toml`:

```toml
[project.optional-dependencies]
dev = ["pytest>=8", "pytest-cov>=5", "httpx>=0.27", "ruff>=0.6"]
# Image detector (IMAGE_DETECTOR=clip). Install torch from the CPU index:
#   pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[image]"
image = ["torch>=2.3", "torchvision>=0.18", "transformers>=4.44", "easyocr>=1.7", "pillow>=10"]
```

Install locally: `cd apps/api && pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[image,dev]"`.

- [x] **Step 2: Write the failing tests**

`apps/api/tests/test_image_clip.py`:

```python
import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
PIL = pytest.importorskip("PIL.Image")

from moderation_api.detectors.base import DetectorInput  # noqa: E402
from moderation_api.detectors.image_clip import ImageClipDetector, _Head  # noqa: E402
from moderation_api.detectors.image_utils import InvalidImage  # noqa: E402
from moderation_api.detectors.stub import StubTextDetector  # noqa: E402


class _Tok:
    def __call__(self, texts, **kw):
        ids = torch.tensor([[1 + (len(t) % 90), 2, 3] for t in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _png(color="red") -> bytes:
    buf = io.BytesIO()
    PIL.new("RGB", (64, 48), color).save(buf, format="PNG")
    return buf.getvalue()


def _fake_ocr(img):
    # easyocr format: (four corner points, text, confidence)
    return [([[4, 4], [30, 4], [30, 14], [4, 14]], "stubhate", 0.9)]


@pytest.fixture
def detector():
    torch.manual_seed(0)
    cfg = transformers.CLIPConfig(
        text_config={"vocab_size": 99, "hidden_size": 32, "intermediate_size": 37,
                     "num_hidden_layers": 2, "num_attention_heads": 4,
                     "max_position_embeddings": 77},
        vision_config={"hidden_size": 32, "intermediate_size": 37, "num_hidden_layers": 2,
                       "num_attention_heads": 4, "image_size": 32, "patch_size": 8},
        projection_dim=16,
    )
    proc = transformers.CLIPImageProcessor(
        size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}
    )
    head = _Head(16, 8)
    text = StubTextDetector()
    text.load()
    return ImageClipDetector.from_components(
        text_detector=text,
        clip=transformers.CLIPModel(cfg).eval(),
        image_processor=proc,
        tokenizer=_Tok(),
        head=head.eval(),
        cfg={"alpha": 0.5, "labels": ["hate", "offensive", "harassment", "neutral"],
             "ocr_max_side": 1024},
        version="image-clip-test",
        ocr=_fake_ocr,
    )


def test_predict_fuses_text_branch_and_defers(detector):
    out = detector.predict(DetectorInput(image=_png(), caption="look"))
    assert out.model_version == "image-clip-test"
    assert out.extra["ocr_text"] == "stubhate"
    assert out.extra["text"] == "stubhate look"
    assert abs(sum(out.scores.values()) - 1) < 1e-6
    # stub text says hate with 0.9; alpha 0.5 → hate gets at least 0.45
    assert out.scores["hate"] >= 0.45
    assert out.label == "hate"
    assert out.explanation.method == "pending"


def test_explain_gives_spans_and_regions(detector):
    inp = DetectorInput(image=_png(), caption="look")
    out = detector.predict(inp)
    expl = detector.explain(inp, out)
    assert expl.method == "occlusion+gradcam"
    assert expl.spans and expl.spans[0].text == "stubhate"
    assert 1 <= len(expl.regions) <= 4  # ≤ 3 Grad-CAM boxes + OCR word box(es)
    assert all(0 <= r.x <= 1 and 0 <= r.w <= 1 for r in expl.regions)


def test_corrupt_image_raises(detector):
    with pytest.raises(InvalidImage):
        detector.predict(DetectorInput(image=b"\x89PNG\r\n\x1a\nnot really"))
```

`apps/api/tests/test_bench_image.py`:

```python
from scripts.bench_image import percentiles


def test_percentiles():
    p = percentiles([float(x) for x in range(1, 101)])
    assert p == {"n": 100, "p50": 50.5, "p95": 95.05}
```

(If `scripts` is not importable from tests, add an empty `apps/api/scripts/__init__.py`.)

- [x] **Step 3: Run tests to verify they fail**

Run: `cd apps/api && pytest tests/test_image_clip.py tests/test_bench_image.py -v`
Expected: FAIL with `ModuleNotFoundError` (both modules missing)

- [x] **Step 4: Implement** `apps/api/moderation_api/detectors/image_clip.py`

```python
"""Image/meme detector: easyocr text + CLIP fusion head, fused with the text detector.

torch, transformers, easyocr and PIL are imported lazily so the API runs without them
when IMAGE_DETECTOR is not "clip".
"""

import io
import json
import os
from pathlib import Path

import numpy as np

from moderation_api.detectors.base import (
    LABELS,
    DetectorInput,
    DetectorOutput,
    Explanation,
)
from moderation_api.detectors.image_utils import (
    InvalidImage,
    OcrWord,
    cam_to_regions,
    fuse_scores,
    join_text,
    regions_for_spans,
)
from moderation_api.normalize import normalize


def _head_class():
    from torch import nn

    class Head(nn.Module):
        # Same layout as ml/moderation_ml/image/fusion.py FusionHead, so state dicts load.
        def __init__(self, dim: int, hidden: int = 512, n_labels: int = 4):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(3 * dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, n_labels)
            )

        def forward(self, img, txt):
            import torch

            return self.net(torch.cat([img, txt, img * txt], dim=-1))

    return Head


def _Head(dim: int, hidden: int = 512):  # noqa: N802  (factory used by tests)
    return _head_class()(dim, hidden)


def _features(out):
    import torch

    if isinstance(out, torch.Tensor):
        return out
    for name in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, name, None)
        if v is not None:
            return v
    raise TypeError(f"unexpected CLIP output {type(out).__name__}")


class ImageClipDetector:
    name = "image"

    def __init__(self, path, text_detector, threads=2, defer_explanations=True, ocr=None):
        self.path = Path(path)
        self.text = text_detector
        self.threads = threads
        self.defer = defer_explanations
        self._ocr = ocr
        self.version = ""
        self.clip = None

    @classmethod
    def from_components(cls, *, text_detector, clip, image_processor, tokenizer, head, cfg,
                        version, ocr, defer_explanations=True):
        d = cls(".", text_detector, defer_explanations=defer_explanations, ocr=ocr)
        d.clip, d.proc, d.tok, d.head, d.cfg, d.version = (
            clip, image_processor, tokenizer, head, cfg, version)
        return d

    def load(self) -> None:
        import torch
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

        torch.set_num_threads(self.threads)
        self.cfg = json.loads((self.path / "config.json").read_text())
        self.version = (self.path / "version.txt").read_text().strip()
        clip_dir = self.path / "clip"
        self.clip = CLIPModel.from_pretrained(clip_dir).eval()
        self.proc = CLIPImageProcessor.from_pretrained(clip_dir)
        self.tok = CLIPTokenizerFast.from_pretrained(clip_dir)
        self.head = _Head(self.cfg["dim"], self.cfg["hidden"])
        self.head.load_state_dict(
            torch.load(self.path / "fusion_head.pt", map_location="cpu", weights_only=True)
        )
        self.head.eval()
        if self._ocr is None:
            import easyocr

            reader = easyocr.Reader(
                self.cfg["ocr_langs"],
                gpu=False,
                model_storage_directory=os.environ.get("EASYOCR_MODULE_PATH"),
                download_enabled=os.environ.get("EASYOCR_MODULE_PATH") is None,
            )
            self._ocr = reader.readtext

    def health(self) -> bool:
        return self.clip is not None

    # --- pieces -------------------------------------------------------------------------
    def _decode(self, data: bytes):
        from PIL import Image, UnidentifiedImageError

        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError, ValueError) as e:
            raise InvalidImage(str(e)) from e
        return img.convert("RGB")

    def _ocr_words(self, img) -> list[OcrWord]:
        side = self.cfg.get("ocr_max_side", 1024)
        scale = min(1.0, side / max(img.size))
        small = img.resize((round(img.width * scale), round(img.height * scale))) if scale < 1 else img
        w, h = small.size
        words: list[OcrWord] = []
        for box, text, conf in self._ocr(np.array(small)):
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            for token in str(text).split():
                words.append(OcrWord(token, min(xs) / w, min(ys) / h,
                                     (max(xs) - min(xs)) / w, (max(ys) - min(ys)) / h, float(conf)))
        return words

    def _text_emb(self, text: str):
        import torch

        enc = self.tok([text], padding=True, truncation=True, max_length=77, return_tensors="pt")
        with torch.no_grad():
            t = _features(self.clip.get_text_features(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]))
        return torch.nn.functional.normalize(t, dim=-1)

    def _pixels(self, img):
        return self.proc(images=[img], return_tensors="pt")["pixel_values"]

    # --- Detector -------------------------------------------------------------------------
    def predict(self, inp: DetectorInput) -> DetectorOutput:
        import torch

        img = self._decode(inp.image or b"")
        words = self._ocr_words(img)
        ocr_text = " ".join(w.text for w in words)
        text, offsets = join_text(words, inp.caption)
        with torch.no_grad():
            i_emb = torch.nn.functional.normalize(
                _features(self.clip.get_image_features(pixel_values=self._pixels(img))), dim=-1)
            head_p = torch.softmax(self.head(i_emb, self._text_emb(text)), dim=-1)[0].tolist()
        head_scores = dict(zip(self.cfg["labels"], head_p, strict=True))
        text_out = None
        if text.strip():
            text_out = self.text.predict(
                DetectorInput(text=text, normalized_text=normalize(text), language=inp.language))
        scores = fuse_scores(text_out.scores if text_out else None, head_scores, self.cfg["alpha"])
        label = max(LABELS, key=lambda k: scores[k])
        targets = text_out.target_groups if (text_out and label != "neutral") else []
        out = DetectorOutput(
            label=label,
            scores=scores,
            target_groups=targets,
            explanation=Explanation(method="none", normalized_text=normalize(text)),
            model_version=self.version,
            language=inp.language,
            extra={
                "ocr_text": ocr_text,
                "text": text,
                "ocr_words": [w.__dict__ for w in words],
                "offsets": offsets,
            },
        )
        if label != "neutral":
            if self.defer:
                out.explanation = Explanation(method="pending", normalized_text=normalize(text))
            else:
                out.explanation = self.explain(inp, out)
        return out

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        return [self.predict(i) for i in inps]

    def explain(self, inp: DetectorInput, out: DetectorOutput) -> Explanation:
        text = out.extra.get("text", "")
        if out.label == "neutral":
            return Explanation(method="none", normalized_text=normalize(text))
        spans = []
        if text.strip():
            t_inp = DetectorInput(text=text, normalized_text=normalize(text), language=inp.language)
            explain = getattr(self.text, "explain", None)
            spans = (explain(t_inp, out) if explain else self.text.predict(t_inp).explanation).spans
        words = [OcrWord(**w) for w in out.extra.get("ocr_words", [])]
        offsets = [tuple(o) for o in out.extra.get("offsets", [])]
        img = self._decode(inp.image or b"")
        regions = cam_to_regions(self._gradcam(img, text, self.cfg["labels"].index(out.label)))
        regions += regions_for_spans(words, offsets, spans)
        return Explanation(method="occlusion+gradcam", spans=spans, regions=regions,
                           normalized_text=normalize(text))

    def _gradcam(self, img, text: str, label_idx: int) -> np.ndarray:
        """Grad-CAM over the input of the last vision layer, for the head's label logit."""
        import torch

        px = self._pixels(img).requires_grad_(True)  # forces a graph with frozen weights
        with torch.enable_grad():
            vis = self.clip.vision_model(pixel_values=px, output_hidden_states=True)
            acts = vis.hidden_states[-2]
            acts.retain_grad()
            i_emb = torch.nn.functional.normalize(
                self.clip.visual_projection(vis.pooler_output), dim=-1)
            logit = self.head(i_emb, self._text_emb(text))[0, label_idx]
            self.clip.zero_grad(set_to_none=True)
            logit.backward()
        a, g = acts[0, 1:].detach(), acts.grad[0, 1:]
        cam = torch.relu((a * g.mean(0)).sum(-1)).numpy()
        side = int(round(len(cam) ** 0.5))
        return cam.reshape(side, side)
```

`apps/api/scripts/bench_image.py`:

```python
"""CPU latency of the image detector: python scripts/bench_image.py <image folder> [n]."""

import statistics
import sys
import time
from pathlib import Path


def percentiles(ms: list[float]) -> dict:
    q = statistics.quantiles(ms, n=100, method="inclusive")
    return {"n": len(ms), "p50": round(q[49], 2), "p95": round(q[94], 2)}


def main() -> None:
    from moderation_api.detectors.base import DetectorInput
    from moderation_api.detectors.registry import DetectorRegistry
    from moderation_api.settings import get_settings

    folder, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 50
    reg = DetectorRegistry(get_settings())
    reg.load_all()
    det = reg.get("image")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})[:n]
    det.predict(DetectorInput(image=files[0].read_bytes()))  # warm-up
    ms = []
    for f in files:
        t = time.perf_counter()
        det.predict(DetectorInput(image=f.read_bytes()))
        ms.append((time.perf_counter() - t) * 1000)
    print(percentiles(ms))


if __name__ == "__main__":
    main()
```

Registry — add the `clip` branch before `elif s.image_detector == "none":`:

```python
        elif s.image_detector == "clip":
            from moderation_api.detectors.image_clip import ImageClipDetector

            img = ImageClipDetector(
                s.image_model_path,
                text_detector=self._detectors["text"],
                threads=s.onnx_threads,
                defer_explanations=s.text_explanations == "deferred",
            )
```

- [x] **Step 5: Run tests**

Run: `cd apps/api && pytest tests/test_image_clip.py tests/test_bench_image.py -v`
Expected: PASS with torch installed; `test_image_clip.py` SKIPPED in an environment without torch (CI api job).

- [x] **Step 6: Real-artifact check (local, after Task 7)**

  Open: needs the trained artifact / owner deploy.

```bash
cd apps/api
IMAGE_DETECTOR=clip IMAGE_MODEL_PATH=../../data/artifacts/image TEXT_DETECTOR=onnx TEXT_MODEL_PATH=../../data/artifacts/text python scripts/bench_image.py ../../data/raw/own_memes/img 50
```
Expected: prints `{'n': 50, 'p50': …, 'p95': …}` (ms). Record in `docs/phase-reports/phase5.md`.

- [x] **Step 7: Lint, full tests, commit**

Run: `cd apps/api && pytest -q && ruff check . && ruff format --check .`

```bash
git add apps/api/moderation_api/detectors/image_clip.py apps/api/moderation_api/detectors/registry.py apps/api/scripts/bench_image.py apps/api/tests/test_image_clip.py apps/api/tests/test_bench_image.py apps/api/pyproject.toml
git commit -m "feat(api): CLIP image detector with OCR, fusion and deferred Grad-CAM regions"
```

### Task 12: Packaging — Docker build arg, artifact download, deploy

**Files:**
- Modify: `apps/api/Dockerfile`, `apps/api/scripts/fetch_artifacts.py`, `apps/api/tests/test_fetch_artifacts.py`, `.github/workflows/deploy-api.yml`, `docs/deploy.md`, `docs/spec/11-infra-devops-observability.md`

**Interfaces:**
- Produces: `fetch(env, download)` also downloads `image/*` when `IMAGE_DETECTOR=clip` and `IMAGE_MODEL_PATH/fusion_head.pt` is missing; returns `"present"` only when every needed artifact is present. Docker `ARG WITH_IMAGE=0`.

- [x] **Step 1: Write the failing test** (append to `apps/api/tests/test_fetch_artifacts.py`)

```python
def test_fetches_image_artifacts_when_clip(tmp_path):
    calls = []
    env = {
        "TEXT_DETECTOR": "stub",
        "IMAGE_DETECTOR": "clip",
        "IMAGE_MODEL_PATH": str(tmp_path / "image"),
        "HF_MODEL_REPO": "org/repo",
    }
    assert fetch(env, download=lambda **kw: calls.append(kw)) == "downloaded"
    assert "image/*" in calls[0]["allow_patterns"]
    assert "text/*" not in calls[0]["allow_patterns"]
    (tmp_path / "image").mkdir()
    (tmp_path / "image" / "fusion_head.pt").write_bytes(b"x")
    assert fetch(env, download=lambda **kw: calls.append(kw)) == "present"
```

- [x] **Step 2: Run to verify it fails**

Run: `cd apps/api && pytest tests/test_fetch_artifacts.py -v`
Expected: FAIL (`not-needed` returned)

- [x] **Step 3: Implement** — replace `fetch` in `scripts/fetch_artifacts.py`:

```python
def fetch(env: Mapping[str, str], download: Callable | None = None) -> str:
    patterns: list[str] = []
    text_dir = Path(env.get("TEXT_MODEL_PATH") or "./artifacts/text")
    image_dir = Path(env.get("IMAGE_MODEL_PATH") or "./artifacts/image")
    if env.get("TEXT_DETECTOR", "stub") == "onnx" and not (text_dir / "model.onnx").exists():
        patterns += ["text/*", "text/**", "langid/*"]
    if env.get("IMAGE_DETECTOR", "none") == "clip" and not (image_dir / "fusion_head.pt").exists():
        patterns += ["image/*", "image/**"]
    needed = env.get("TEXT_DETECTOR", "stub") == "onnx" or env.get("IMAGE_DETECTOR") == "clip"
    if not needed:
        return "not-needed"
    if not patterns:
        return "present"
    repo = env.get("HF_MODEL_REPO")
    if not repo:
        sys.exit("model artifacts are missing and HF_MODEL_REPO is not set")
    if download is None:
        from huggingface_hub import snapshot_download as download
    root = text_dir.parent if any(p.startswith("text") for p in patterns) else image_dir.parent
    download(
        repo_id=repo,
        repo_type="model",
        token=env.get("HF_TOKEN") or None,
        local_dir=str(root),
        allow_patterns=patterns,
    )
    return "downloaded"
```

Update the module docstring's env list to add `IMAGE_DETECTOR, IMAGE_MODEL_PATH (default ./artifacts/image)`. Existing text tests must still pass (they set only `TEXT_DETECTOR`).

- [x] **Step 4: Dockerfile** — replace the `RUN pip install …` line with:

```dockerfile
# WITH_IMAGE=1 adds torch (CPU), CLIP and easyocr for IMAGE_DETECTOR=clip, and bakes the
# easyocr Urdu/English models into the image so the container never downloads them at runtime.
ARG WITH_IMAGE=0
ENV EASYOCR_MODULE_PATH=/app/models/easyocr
RUN pip install . \
 && if [ "$WITH_IMAGE" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
      && pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[image]" \
      && python -c "import easyocr; easyocr.Reader(['ur','en'], gpu=False, model_storage_directory='/app/models/easyocr')" ; \
    fi \
 && mkdir -p /app/artifacts /app/models && chown -R appuser /app/artifacts /app/models
```

Build check: `docker build -t mod-api apps/api` (default, no torch) and `docker build --build-arg WITH_IMAGE=1 -t mod-api-img apps/api`; then `docker run --rm mod-api-img python -c "import torch, easyocr; print(torch.__version__)"`.

- [x] **Step 5: Deploy workflow** — in `.github/workflows/deploy-api.yml`, after `cp infra/hf-space/README.md space/README.md` add:

```bash
          # The Space serves images too; build with torch/easyocr.
          sed -i 's/^ARG WITH_IMAGE=0/ARG WITH_IMAGE=1/' space/Dockerfile
```

- [x] **Step 6: Docs** — `docs/deploy.md`, Space variables table: add `IMAGE_DETECTOR=clip`, `REQUIRE_DETECTORS=text,image`, and the note "the Space image is built with `WITH_IMAGE=1` by the deploy workflow; artifacts `image/` are fetched from `HF_MODEL_REPO` at start". `docs/spec/11-infra-devops-observability.md` env table: add `IMAGE_MODEL_PATH` (`./artifacts/image`) and `EASYOCR_MODULE_PATH` (`/app/models/easyocr` in the image) with `<!-- added during Phase 5 -->`.

- [x] **Step 7: Run tests, lint, commit**

Run: `cd apps/api && pytest -q && ruff check . && ruff format --check .`

```bash
git add apps/api/Dockerfile apps/api/scripts/fetch_artifacts.py apps/api/tests/test_fetch_artifacts.py .github/workflows/deploy-api.yml docs/deploy.md docs/spec/11-infra-devops-observability.md
git commit -m "build(api): optional image stack in Docker, image artifact download, Space deploy"
```

## Track D — Console

### Task 13: Console client for images

**Files:**
- Create: `apps/console/src/lib/image.ts`, `apps/console/src/lib/image.test.ts`
- Modify: `apps/console/src/lib/api.ts`, `apps/console/src/lib/api.test.ts`, `apps/console/src/lib/types.ts`

**Interfaces:**
- Produces: `type Region = { x: number; y: number; w: number; h: number; weight: number }`; `Explanation.regions: Region[]`; `type ImageModerationResponse = TextModerationResponse & { ocr_text: string }`; `moderateImage(file: Blob, caption: string, language: string, key: string): Promise<ImageModerationResponse>`; `regionStyle(r: Region): { left: string; top: string; width: string; height: string }`; `spanText(ocr: string, caption: string): string`. `apiFetch` omits the JSON content-type for `FormData` bodies.

- [x] **Step 1: Write the failing tests**

`apps/console/src/lib/image.test.ts`:

```ts
import { afterEach, expect, it, vi } from "vitest";
import { moderateImage, regionStyle, spanText } from "./image";

afterEach(() => vi.unstubAllGlobals());

it("places a region as percentages of the image", () => {
  expect(regionStyle({ x: 0.1, y: 0.25, w: 0.5, h: 0.125, weight: 1 })).toEqual({
    left: "10%",
    top: "25%",
    width: "50%",
    height: "12.5%",
  });
});

it("joins OCR text and caption like the API does", () => {
  expect(spanText("you idiot", "look")).toBe("you idiot look");
  expect(spanText("", "only caption")).toBe("only caption");
  expect(spanText("only ocr", "")).toBe("only ocr");
});

it("posts multipart without a JSON content-type", async () => {
  const f = vi.fn<typeof fetch>().mockResolvedValue(
    new Response(JSON.stringify({ request_id: "req_1", ocr_text: "" }), { status: 200 }),
  );
  vi.stubGlobal("fetch", f);
  await moderateImage(new Blob(["png"], { type: "image/png" }), "cap", "auto", "mk_test_x");
  const [url, init] = f.mock.calls[0];
  expect(String(url)).toMatch(/\/v1\/moderate\/image$/);
  expect(init?.body).toBeInstanceOf(FormData);
  const headers = init?.headers as Record<string, string>;
  expect(headers["content-type"]).toBeUndefined();
  expect(headers.Authorization).toBe("Bearer mk_test_x");
  const form = init?.body as FormData;
  expect(form.get("caption")).toBe("cap");
  expect(form.get("language")).toBe("auto");
});
```

- [x] **Step 2: Run to verify it fails**

Run: `cd apps/console && npx vitest run src/lib/image.test.ts`
Expected: FAIL (module `./image` not found)

- [x] **Step 3: Implement**

`src/lib/api.ts` — in `apiFetch`, build headers so FormData keeps the browser's multipart boundary:

```ts
  const isForm = typeof FormData !== "undefined" && init.body instanceof FormData;
  const headers: Record<string, string> = {
    ...(isForm ? {} : { "content-type": "application/json" }),
    ...(init.headers as Record<string, string>),
  };
```

`src/lib/types.ts` — add `Region`, add `regions: Region[];` to `Explanation`, and:

```ts
export type Region = { x: number; y: number; w: number; h: number; weight: number };

export type ImageModerationResponse = TextModerationResponse & { ocr_text: string };
```

`src/lib/image.ts`:

```ts
import { apiFetch } from "@/lib/api";
import type { ImageModerationResponse, Region } from "@/lib/types";

const pct = (v: number) => `${Math.round(v * 1000) / 10}%`;

/** CSS box for a region given as fractions of the image's width and height. */
export function regionStyle(r: Region) {
  return { left: pct(r.x), top: pct(r.y), width: pct(r.w), height: pct(r.h) };
}

/** The text the API's spans point into: OCR text, then the caption (empty parts dropped). */
export function spanText(ocr: string, caption: string): string {
  return [ocr, caption].filter(Boolean).join(" ");
}

export function moderateImage(file: Blob, caption: string, language: string, key: string) {
  const form = new FormData();
  form.append("image", file);
  if (caption) form.append("caption", caption);
  form.append("language", language);
  return apiFetch<ImageModerationResponse>("/v1/moderate/image", { method: "POST", body: form }, key);
}
```

Note: `regionStyle({h: 0.125})` gives `"12.5%"` (rounded to one decimal).

- [x] **Step 4: Run tests, typecheck, lint, commit**

Run: `cd apps/console && npm test && npm run typecheck && npx eslint src`
Expected: PASS (existing `api.test.ts` still passes: JSON requests keep `content-type`)

```bash
git add apps/console/src/lib
git commit -m "feat(console): image moderation client (multipart, region boxes, span text)"
```

### Task 14: Playground Image tab with region overlay

**Files:**
- Create: `apps/console/src/components/region-overlay.tsx`, `apps/console/src/components/image-playground.tsx`, `apps/console/e2e/playground-image.spec.ts`
- Modify: `apps/console/src/app/playground/page.tsx` (tabs), `apps/console/playwright.config.ts` (`IMAGE_DETECTOR: "stub"`)

**Interfaces:**
- Consumes: `moderateImage`, `regionStyle`, `spanText` (Task 13); `waitForExplanation(requestId, key)`; `DecisionCard`, `HighlightedText`, `FeedbackDialog`, `KeyPicker`; `Tabs, TabsList, TabsTrigger, TabsContent` from `@/components/ui/tabs`.
- Produces: `<RegionOverlay src regions />` (each box `data-testid="region"`, title shows the weight); `<ImagePlayground apiKey />`.

- [x] **Step 1: Write the failing E2E test** `apps/console/e2e/playground-image.spec.ts`

```ts
import { expect, test } from "@playwright/test";
import { signIn } from "./session";

// 1×1 transparent PNG
const PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
  "base64",
);

test("moderate an image and see the region overlay", async ({ page }) => {
  await signIn(page, "/keys", "u_img");
  await page.getByRole("button", { name: "Create key" }).click();
  await page.getByLabel("Name").fill("images");
  await page.getByRole("button", { name: "Create", exact: true }).click();
  const key = (await page.getByTestId("new-key").textContent())!.trim();
  await page.getByRole("button", { name: "Done" }).click();

  await page.goto("/playground");
  await page.getByLabel("API key").fill(key);
  await page.getByRole("tab", { name: "Image" }).click();
  await page.getByLabel("Image file").setInputFiles({ name: "m.png", mimeType: "image/png", buffer: PNG });
  await page.getByLabel("Caption").fill("you stubhate");
  await page.getByRole("button", { name: "Moderate image" }).click();
  await expect(page.getByTestId("label-badge")).toHaveText("hate");
  await expect(page.getByTestId("region")).toHaveCount(1);
  await expect(page.getByTestId("highlighted").locator("mark")).toHaveText("stubhate");
});
```

In `playwright.config.ts`, add `IMAGE_DETECTOR: "stub",` to the API `env`.

- [x] **Step 2: Run to verify it fails**

Run: `cd apps/console && E2E_PYTHON=../api/.venv/Scripts/python npx playwright test e2e/playground-image.spec.ts`
Expected: FAIL (no "Image" tab)

- [x] **Step 3: Implement**

`src/components/region-overlay.tsx`:

```tsx
import { regionStyle } from "@/lib/image";
import type { Region } from "@/lib/types";

export function RegionOverlay({ src, regions }: { src: string; regions: Region[] }) {
  return (
    <div className="relative inline-block max-w-full">
      {/* eslint-disable-next-line @next/next/no-img-element -- local object URL, not optimisable */}
      <img src={src} alt="Uploaded image" className="block max-h-96 max-w-full rounded-md border" />
      {regions.map((r, i) => (
        <div
          key={i}
          data-testid="region"
          title={`weight ${r.weight.toFixed(2)}`}
          className="absolute rounded-sm border-2 border-red-600"
          style={{ ...regionStyle(r), backgroundColor: `rgba(220, 38, 38, ${0.15 + 0.25 * r.weight})` }}
        />
      ))}
    </div>
  );
}
```

`src/components/image-playground.tsx`:

```tsx
"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import { DecisionCard } from "@/components/decision-card";
import { FeedbackDialog } from "@/components/feedback-dialog";
import { HighlightedText } from "@/components/highlighted-text";
import { RegionOverlay } from "@/components/region-overlay";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ApiProblem } from "@/lib/api";
import { waitForExplanation } from "@/lib/explanation";
import { moderateImage, spanText } from "@/lib/image";
import type { ImageModerationResponse } from "@/lib/types";

export function ImagePlayground({ apiKey }: { apiKey: string }) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [caption, setCaption] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ caption: string; res: ImageModerationResponse } | null>(null);

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    try {
      const res = await moderateImage(file, caption, "auto", apiKey);
      setResult({ caption, res });
      setBusy(false);
      if (res.explanation.method === "pending") {
        const done = await waitForExplanation(res.request_id, apiKey);
        setResult((cur) =>
          cur?.res.request_id === res.request_id
            ? { ...cur, res: { ...cur.res, explanation: done.explanation } }
            : cur,
        );
      }
    } catch (err) {
      toast.error(err instanceof ApiProblem ? `${err.problem.title}: ${err.problem.detail}` : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-8 md:grid-cols-2">
      <form onSubmit={submit} className="space-y-4">
        <div className="space-y-2">
          <Label htmlFor="image-file">Image file</Label>
          <Input
            id="image-file"
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
          <p className="text-xs text-muted-foreground">PNG, JPEG or WEBP, up to 5 MB.</p>
        </div>
        <div className="space-y-2">
          <Label htmlFor="caption">Caption</Label>
          <Input id="caption" maxLength={2000} value={caption} onChange={(e) => setCaption(e.target.value)} />
        </div>
        <Button type="submit" disabled={busy || !apiKey || !file}>
          {busy ? "Checking…" : "Moderate image"}
        </Button>
      </form>

      <section className="space-y-4" aria-live="polite">
        {result && preview ? (
          <>
            <DecisionCard decision={result.res.decision} />
            <RegionOverlay src={preview} regions={result.res.explanation.regions ?? []} />
            <HighlightedText
              text={spanText(result.res.ocr_text, result.caption)}
              spans={result.res.explanation.spans}
            />
            {result.res.explanation.method === "pending" && (
              <p className="text-xs text-muted-foreground">Finding the words and areas behind this decision…</p>
            )}
            <p className="text-xs text-muted-foreground">
              {result.res.model_version} · {result.res.language_detected} · {result.res.latency_ms} ms ·{" "}
              <span className="font-mono">{result.res.request_id}</span>
            </p>
            <FeedbackDialog requestId={result.res.request_id} apiKey={apiKey} />
          </>
        ) : (
          <p className="text-sm text-muted-foreground">Results appear here.</p>
        )}
      </section>
    </div>
  );
}
```

`src/app/playground/page.tsx` — keep the existing text form and result section unchanged, but move the `KeyPicker` above both tabs and wrap the two modes:

```tsx
// new imports
import { ImagePlayground } from "@/components/image-playground";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

// return value
  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">Playground</h1>
      <div className="max-w-md">
        <KeyPicker value={apiKey} onChange={setApiKey} />
      </div>
      <Tabs defaultValue="text">
        <TabsList>
          <TabsTrigger value="text">Text</TabsTrigger>
          <TabsTrigger value="image">Image</TabsTrigger>
        </TabsList>
        <TabsContent value="text">{/* existing grid: text <form> (minus the h1 and KeyPicker) + result <section> */}</TabsContent>
        <TabsContent value="image">
          <ImagePlayground apiKey={apiKey} />
        </TabsContent>
      </Tabs>
    </div>
  );
```

Concretely: delete `<h1 …>Playground</h1>` and `<KeyPicker …/>` from inside the text `<form>`, and place the whole previous `<div className="grid gap-8 md:grid-cols-2">…</div>` inside `<TabsContent value="text">`. Check `src/components/ui/tabs.tsx` exports these four names (shadcn base-nova does); if a name differs, use the file's export.

- [x] **Step 4: Run all console checks**

Run: `cd apps/console && npm test && npm run typecheck && npx eslint src && E2E_PYTHON=../api/.venv/Scripts/python npx playwright test`
Expected: PASS — the existing text playground spec still passes (the "API key" label and "Moderate" button are unchanged).

- [x] **Step 5: Commit**

```bash
git add apps/console/src apps/console/e2e/playground-image.spec.ts apps/console/playwright.config.ts
git commit -m "feat(console): playground Image tab with region overlay"
```

## Track E — Deploy and exit

### Task 15: Deploy, measure, report

**Files:**
- Create: `infra/k6/image.js`
- Modify: `docs/phase-reports/phase5.md`, `docs/spec/14-roadmap-gates.md` (tick boxes), `docs/superpowers/plans/README.md` (status)

- [x] **Step 1: k6 script** `infra/k6/image.js`

```js
import http from "k6/http";
import { check } from "k6";

// One user, sequential requests: measures per-image latency, not throughput.
export const options = {
  vus: 1,
  iterations: Number(__ENV.ITERATIONS || 100),
  thresholds: { http_req_duration: ["p(95)<2000"], http_req_failed: ["rate<0.01"] },
};
const BASE = __ENV.API_BASE_URL || "http://localhost:8000";
const KEY = __ENV.API_KEY;
const files = (__ENV.IMAGES || "").split(",").filter(Boolean).map((p) => open(p, "b"));

export default function () {
  const data = files[Math.floor(Math.random() * files.length)];
  const res = http.post(
    `${BASE}/v1/moderate/image`,
    { image: http.file(data, "meme.jpg", "image/jpeg") },
    { headers: { Authorization: `Bearer ${KEY}` } },
  );
  check(res, { "200": (r) => r.status === 200, "has model_version": (r) => r.status === 200 && r.json("model_version") !== undefined });
}

export function handleSummary(data) {
  return { [__ENV.SUMMARY_PATH || "infra/k6/results/latest-image.json"]: JSON.stringify(data, null, 2) };
}
```

Images used for the run are synthetic or Hateful Memes dev images from `data/` (never committed).

- [x] **Step 2: Deploy.** Set Space variables `IMAGE_DETECTOR=clip`, `REQUIRE_DETECTORS=text,image`; first build locally (`docker build --build-arg WITH_IMAGE=1 apps/api`), then re-add the `sed -i 's/^ARG WITH_IMAGE=0/ARG WITH_IMAGE=1/' space/Dockerfile` line to `.github/workflows/deploy-api.yml` and push to `main` (or upload manually with the same `sed`). Set `IMAGE_DETECTOR=clip` only after `image/` (with `version.txt`) is uploaded to `HF_MODEL_REPO`, otherwise startup fails for all detectors. Wait for `RUNNING`; `curl https://<space>.hf.space/health` → `"image": "ok"`.
- [ ] **Step 3: Smoke test.** From the console playground Image tab, moderate three images (one neutral photo, one English meme, one Urdu-script meme). Record label, OCR text quality, regions shown, latency.
- [ ] **Step 4: Latency.** Run `k6 run -e API_BASE_URL=… -e API_KEY=… -e IMAGES=a.jpg,b.jpg,… infra/k6/image.js` and query server-side `latency_ms` p50/p95 for `endpoint = 'image'` in that window. Exit check: p95 < 2 s. If not met, try in order: `ocr_max_side` 768 in `config.json`, `ONNX_THREADS`/torch threads = 2, then document.
- [ ] **Step 5: Report and gates.** Complete `docs/phase-reports/phase5.md` (metrics from Task 7, bench from Task 11, k6 and smoke results from this task, known gaps). Tick the Phase 5 boxes in `docs/spec/14-roadmap-gates.md` that are met (leave others open with a one-line reason). In `docs/superpowers/plans/README.md` set Phase 5 status to `done` or `in progress`.
- [ ] **Step 6: Commit**

Open: needs the trained artifact / owner deploy.

```bash
git add infra/k6/image.js docs/phase-reports/phase5.md docs/spec/14-roadmap-gates.md docs/superpowers/plans/README.md
git commit -m "docs: Phase 5 deployment, latency and exit status"
```

---

## Phase 5 exit checklist

- [ ] `/v1/moderate/image` live with OCR (en + ur), CLIP fusion, spans + regions (Tasks 10–12, 15)
- [x] AUROC ≥ 0.75 on Hateful Memes dev-seen (Task 7)
- [ ] `own_memes` 300–500 labelled, κ reported, macro-F1 reported (Tasks 2, 7)
- [ ] p95 < 2 s on CPU (Tasks 11, 15)
- [x] Playground Image tab with region overlay; Playwright passes (Task 14)

## Self-review notes

- Spec 07 coverage: decode + limits (T10 sniff/size, T11 decode), OCR en+ur at 1024 (T11, T12 baked models), text branch (T11 via the registered text detector), vision branch + fusion head (T3–T5, T11), fusion α (T3, T5), explanation spans + Grad-CAM ≤ 3 + OCR word boxes (T8, T11), artifact layout (T5, T6), datasets (T1, T2; MultiBully-Ex deferred with a spec note), evaluation (T6; OCR word accuracy; latency via T11 bench and T15), serving with lazy heavy imports (T11). `HttpDetector` is Phase 6.
- Spec 02 coverage: multipart and base64 JSON, caption ≤ 2,000, 413/415/400/422/503, `ocr_text`, `regions` as fractions, `model_version` (T10).
- Types used across tasks: `MemeRecord` (T1) in T2–T7; `LABELS` order `hate, offensive, harassment, neutral` everywhere; `FusionHead.net` layout (T3) mirrored by the API `_Head` (T11) so `fusion_head.pt` loads; `config.json` keys written in T5 (`dim, hidden, alpha, labels, ocr_langs, ocr_max_side, clip_size, n_train`) read in T6 and T11; `extra["ocr_text"]` produced by T9/T11 and read by T10; `complete_explanation(..., detector)` (T10) used for image; `regions` on `Explanation` (console T13) matches API `RegionOut`.
