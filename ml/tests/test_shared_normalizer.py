def test_ml_uses_the_api_normaliser():
    from moderation_api.normalize import normalize

    assert normalize("k4​fir") == "kafir"
