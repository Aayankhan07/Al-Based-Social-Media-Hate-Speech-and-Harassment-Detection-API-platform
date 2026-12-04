import argparse
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from moderation_ml.schema import read_jsonl


class TfidfPredictor:
    def __init__(self) -> None:
        self.pipe = Pipeline(
            [
                (
                    "feats",
                    FeatureUnion(
                        [
                            (
                                "word",
                                TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                            ),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(2, 5),
                                    min_df=2,
                                    sublinear_tf=True,
                                ),
                            ),
                        ]
                    ),
                ),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)),
            ]
        )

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
