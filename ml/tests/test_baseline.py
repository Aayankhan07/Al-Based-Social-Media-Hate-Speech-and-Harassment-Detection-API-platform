from moderation_ml.train.baseline_tfidf import TfidfPredictor


def test_baseline_fits_and_roundtrips(tmp_path):
    texts = ["i hate those people", "nice day", "you idiot", "lovely"] * 5
    labels = ["hate", "neutral", "offensive", "neutral"] * 5
    m = TfidfPredictor().fit(texts, labels)
    assert m.predict_texts(["you idiot"]) == ["offensive"]
    m.save(tmp_path)
    assert TfidfPredictor.load(tmp_path).predict_texts(["nice day"]) == ["neutral"]
