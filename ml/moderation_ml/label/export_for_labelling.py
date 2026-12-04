import argparse
import csv
import json
import re
from pathlib import Path

COLUMNS = ("id", "text", "language", "label", "target_groups", "uncertain", "note")

# DECISION: copy of the API's Phase 0 heuristic (apps/api/moderation_api/langid.py) so the ml
# package does not depend on the API package. Annotators correct the pre-filled value.
_ARABIC = re.compile("[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_UR_LATN_STOP = set(
    "hai nahi kya mein tum yeh woh ke ki ka aur bhi ho hain se ko ne bhai kahan kyun".split()
)


def guess_language(text: str) -> str:
    letters = _LETTER.findall(text)
    if letters and len(_ARABIC.findall(text)) / len(letters) >= 0.3:
        return "ur"
    words = re.findall(r"[a-z]+", text.lower())
    return "ur-Latn" if sum(w in _UR_LATN_STOP for w in words) >= 2 else "en"


def export(candidates: Path, out_dir: Path) -> tuple[Path, Path]:
    with open(candidates, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = (out_dir / "to_label_A.csv", out_dir / "to_label_B.csv")
    for path in paths:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for r in rows:
                w.writerow(
                    {
                        "id": r["id"],
                        "text": r["text"],
                        "language": guess_language(r["text"]),
                        "label": "",
                        "target_groups": "",
                        "uncertain": "0",
                        "note": "",
                    }
                )
    return paths


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--candidates", type=Path, default=Path("data/raw/own/candidates.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/raw/own"))
    a = p.parse_args(argv)
    for path in export(a.candidates, a.out):
        print("wrote", path)


if __name__ == "__main__":
    main()
