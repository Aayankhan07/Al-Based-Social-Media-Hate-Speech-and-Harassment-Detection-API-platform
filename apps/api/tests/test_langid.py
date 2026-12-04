from moderation_api.langid import detect_language


def test_urdu_script():
    assert detect_language("یہ ایک جملہ ہے") == "ur"


def test_roman_urdu():
    assert detect_language("yeh kya hai bhai tum kahan ho") == "ur-Latn"


def test_english():
    assert detect_language("this is a plain english sentence") == "en"


def test_build_langid_heuristic_default():
    from moderation_api.langid import HeuristicLangId, build_langid
    from moderation_api.settings import Settings

    lid = build_langid(Settings(_env_file=None))
    assert isinstance(lid, HeuristicLangId)
    assert lid.detect("yeh kya hai bhai tum kahan ho") == "ur-Latn"


def test_charngram_loader(tmp_path):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from moderation_api.langid import CharNgramLangId, build_langid
    from moderation_api.settings import Settings

    pipe = Pipeline(
        [("t", TfidfVectorizer(analyzer="char", ngram_range=(1, 3))), ("c", LogisticRegression())]
    ).fit(["hello there friend", "kya haal hai bhai", "کیا حال ہے"], ["en", "ur-Latn", "ur"])
    joblib.dump(pipe, tmp_path / "model.joblib")
    lid = build_langid(
        Settings(_env_file=None, langid_detector="charngram", langid_model_path=str(tmp_path))
    )
    assert isinstance(lid, CharNgramLangId)
    assert lid.detect("کیا حال ہے") == "ur"


def test_moderate_uses_app_langid(client, auth):
    r = client.post(
        "/v1/moderate/text", json={"text": "yeh kya hai bhai tum kahan ho"}, headers=auth
    )
    assert r.json()["language_detected"] == "ur-Latn"


def test_moderate_uses_configured_langid(app, client, auth):
    class Fixed:
        def detect(self, text):
            return "ur"

    app.state.langid = Fixed()
    r = client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth)
    assert r.json()["language_detected"] == "ur"
