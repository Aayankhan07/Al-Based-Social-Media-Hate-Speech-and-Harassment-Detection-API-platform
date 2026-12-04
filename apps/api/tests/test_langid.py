from moderation_api.langid import detect_language


def test_urdu_script():
    assert detect_language("یہ ایک جملہ ہے") == "ur"


def test_roman_urdu():
    assert detect_language("yeh kya hai bhai tum kahan ho") == "ur-Latn"


def test_english():
    assert detect_language("this is a plain english sentence") == "en"
