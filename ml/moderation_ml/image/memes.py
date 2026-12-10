"""Meme records: one image + the text written on it + a label."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from moderation_ml.data.split import SEED
from moderation_ml.label.agreement import per_label_kappa
from moderation_ml.schema import LABELS, TARGET_GROUPS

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
    path.write_text(f"{digest}  {len(recs)} records\n", encoding="utf-8")
    return digest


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


def unpaired_files(a: dict[str, dict], b: dict[str, dict]) -> tuple[list[str], list[str]]:
    """Files labelled by only one annotator: (only in A, only in B). They are not merged."""
    return sorted(set(a) - set(b)), sorted(set(b) - set(a))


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


def write_disagreements(
    path: Path, a: dict, b: dict, files: list[str], adjudicated: dict[str, str] | None = None
) -> None:
    """Write every disagreeing file; `final` is kept from `adjudicated`, blank otherwise."""
    adjudicated = adjudicated or {}
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label_a", "label_b", "final"])
        for name in files:
            w.writerow([name, a[name]["label"], b[name]["label"], adjudicated.get(name, "")])


def read_adjudicated(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            final = r["final"].strip()
            if not final:
                continue
            if final not in LABELS:
                raise ValueError(f"{path}: {r['file']}: unknown final label {final!r}")
            out[r["file"]] = final
    return out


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


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Build meme record files")
    sub = p.add_subparsers(dest="cmd", required=True)
    hm = sub.add_parser("hateful", help="Hateful Memes (licensed release laid out under --root)")
    hm.add_argument("--root", type=Path, default=Path("data/raw/hateful_memes"))
    hm.add_argument("--out", type=Path, default=Path("data/processed/memes/hateful_memes.jsonl"))
    hm.add_argument("--manifest", type=Path, default=Path("ml/data/manifests/hateful_memes.sha256"))
    own = sub.add_parser("own", help="merge two annotators' CSVs for data/raw/own_memes")
    own.add_argument("--a", type=Path, default=Path("data/raw/own_memes/labels_a.csv"))
    own.add_argument("--b", type=Path, default=Path("data/raw/own_memes/labels_b.csv"))
    own.add_argument(
        "--disagreements", type=Path, default=Path("data/raw/own_memes/disagreements.csv")
    )
    own.add_argument("--out", type=Path, default=Path("data/processed/memes/own_memes.jsonl"))
    own.add_argument("--manifest", type=Path, default=Path("ml/data/manifests/own_memes.sha256"))
    a = p.parse_args(argv)
    if a.cmd == "hateful":
        recs = unify_hateful_memes(a.root)
        write_memes(a.out, recs)
        print(f"{len(recs)} records, manifest {write_meme_manifest(a.manifest, recs)[:12]}")
    if a.cmd == "own":
        ann_a, ann_b = read_annotations(a.a), read_annotations(a.b)
        print("kappa per label:", {k: round(v, 3) for k, v in meme_kappa(ann_a, ann_b).items()})
        only_a, only_b = unpaired_files(ann_a, ann_b)
        for who, files in (("A", only_a), ("B", only_b)):
            if files:
                shown = ", ".join(files[:10]) + (" ..." if len(files) > 10 else "")
                print(f"{len(files)} files labelled only by {who} (skipped): {shown}")
        adjudicated = read_adjudicated(a.disagreements)
        disagreeing = sorted(
            f for f in set(ann_a) & set(ann_b) if ann_a[f]["label"] != ann_b[f]["label"]
        )
        recs, unresolved = merge_annotations(ann_a, ann_b, adjudicated)
        if unresolved:
            write_disagreements(a.disagreements, ann_a, ann_b, disagreeing, adjudicated)
            raise SystemExit(f"{len(unresolved)} disagreements: fill 'final' in {a.disagreements}")
        recs = split_memes(recs)
        write_memes(a.out, recs)
        print(f"{len(recs)} records, manifest {write_meme_manifest(a.manifest, recs)[:12]}")


if __name__ == "__main__":
    main()
