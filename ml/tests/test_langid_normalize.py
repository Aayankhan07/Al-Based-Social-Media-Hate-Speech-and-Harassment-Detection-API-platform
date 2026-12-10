from moderation_ml.schema import Record
from moderation_ml.train import langid_train


def test_langid_trains_on_normalised_text(monkeypatch):
    seen = []

    def spy(text):
        seen.append(text)
        return text

    monkeypatch.setattr(langid_train, "normalize", spy)
    recs = [
        Record(id=f"d:{i}", dataset="d", text=t, language=lang, label="neutral", split="train")
        for i, (t, lang) in enumerate(
            [("hello there friend", "en"), ("kya haal hai bhai", "ur-Latn")] * 3
        )
    ]
    langid_train.train_langid(recs)
    assert len(seen) == len(recs)
