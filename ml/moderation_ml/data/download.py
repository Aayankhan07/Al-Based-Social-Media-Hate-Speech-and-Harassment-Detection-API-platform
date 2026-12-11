import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

DAVIDSON_URL = (
    "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/"
    "master/data/labeled_data.csv"
)


def _http(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)


def extract_all(dest: Path) -> None:
    """Unpack every zip in dest, including zips inside zips; remove each archive afterwards."""
    while zips := sorted(dest.glob("*.zip")):
        for z in zips:
            with zipfile.ZipFile(z) as f:
                f.extractall(dest)
            z.unlink()


def _kaggle(competition: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["kaggle", "competitions", "download", "-c", competition, "-p", str(dest)], check=True
        )
        extract_all(dest)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        sys.exit(
            f"Kaggle download failed ({e}). Save a Kaggle API token to ~/.kaggle/access_token "
            f"(or set KAGGLE_API_TOKEN), accept the "
            f"competition rules at https://www.kaggle.com/c/{competition}, and re-run."
        )


URDU_ABUSIVE_URL = (
    "https://github.com/pervezbcs/Urdu-Abusive-Dataset/raw/master/Urdu%20Abusive%20Dataset.zip"
)


HS_URDU_URL = "https://github.com/umairarshad786/XAIHate/raw/main/HS%20Urdu.xlsx"


def _http_zip(url: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest / "download.zip")
    extract_all(dest)


def _hf(name: str, dest: Path, config: str | None = None) -> None:
    from datasets import load_dataset

    load_dataset(name, config).save_to_disk(str(dest))


def _manual(note: str):
    def fetch(dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        sys.exit(f"Manual step required for {dest.name}: {note}")

    return fetch


SOURCES: dict[str, dict] = {
    "davidson": {
        "files": ["labeled_data.csv"],
        "fetch": lambda d: _http(DAVIDSON_URL, d / "labeled_data.csv"),
    },
    "hatexplain": {
        "files": ["dataset_dict.json"],
        "fetch": lambda d: _hf("Hate-speech-CNERG/hatexplain", d),
    },
    "ruhsold": {
        "files": ["dataset_dict.json"],
        "fetch": lambda d: _hf("community-datasets/roman_urdu_hate_speech", d, "Fine_Grained"),
    },
    "urdu_abusive": {
        "files": ["Urdu Abusive Dataset.csv"],
        "fetch": lambda d: _http_zip(URDU_ABUSIVE_URL, d),
    },
    # HateInsights (PeerJ CS 2024). No licence in the repo; used for research with citation
    # (project decision 2026-12-05, see docs/phase-reports/phase1.md).
    "hs_urdu": {
        "files": ["HS Urdu.xlsx"],
        "fetch": lambda d: _http(HS_URDU_URL, d / "HS Urdu.xlsx"),
    },
    "jigsaw": {
        "files": ["train.csv"],
        "fetch": lambda d: _kaggle("jigsaw-toxic-comment-classification-challenge", d),
    },
    "jigsaw_bias": {
        "files": ["train.csv"],
        "fetch": lambda d: _kaggle("jigsaw-unintended-bias-in-toxicity-classification", d),
    },
    "hocurdu": {
        "files": ["hocurdu.csv"],
        "fetch": _manual(
            "download the UEF-HOCUrdu CSV from the paper's data link (IEEE Access 2025) and "
            "save as hocurdu.csv with columns text,label"
        ),
    },
    "ruold": {
        "files": ["ruold.csv"],
        "fetch": _manual(
            "download RU-OLD from the MDPI Algorithms 2025 supplementary material and save as "
            "ruold.csv with columns text,label"
        ),
    },
    # Instagram cyberbullying sessions (Hosseinmardi et al.) for the thread detector
    # (docs/spec/06-thread-detector.md). Access is by request; the loader is written once the
    # file is in hand and its columns are known.
    "instagram_sessions": {
        "files": ["sessions.csv"],
        "fetch": _manual(
            "request the Instagram cyberbullying session dataset (Hosseinmardi et al.) from "
            "the dataset authors and save the session file they send as sessions.csv"
        ),
    },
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
