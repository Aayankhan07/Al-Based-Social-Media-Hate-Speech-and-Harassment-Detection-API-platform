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
