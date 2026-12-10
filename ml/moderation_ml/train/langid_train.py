import argparse
from pathlib import Path

import joblib
from moderation_api.normalize import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from moderation_ml.schema import Record, read_jsonl


def train_langid(records: list[Record]) -> Pipeline:
    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, sublinear_tf=True),
            ),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    # The API identifies the language of normalised text, so train on the same.
    pipe.fit([normalize(r.text) for r in records], [r.language for r in records])
    return pipe


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("artifacts/langid"))
    a = p.parse_args(argv)
    files = sorted(a.data.glob("*.jsonl"))
    recs = [r for f in files for r in read_jsonl(f) if r.split == "train"]
    pipe = train_langid(recs)
    a.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, a.out / "model.joblib")
    (a.out / "version.txt").write_text("langid-charngram-v1")
    test = [r for f in files for r in read_jsonl(f) if r.split == "test"]
    preds = pipe.predict([normalize(r.text) for r in test])
    acc = sum(p == r.language for p, r in zip(preds, test, strict=True)) / max(1, len(test))
    print(f"langid test accuracy {acc:.4f} (target >= 0.97)")


if __name__ == "__main__":
    main()
