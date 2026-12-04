import re
from typing import Literal

Lang = Literal["en", "ur", "ur-Latn"]

_ARABIC = re.compile("[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_UR_LATN_STOP = {
    "hai",
    "nahi",
    "kya",
    "mein",
    "tum",
    "yeh",
    "woh",
    "ke",
    "ki",
    "ka",
    "aur",
    "bhi",
    "ho",
    "hain",
    "se",
    "ko",
    "ne",
    "bhai",
    "kahan",
    "kyun",
}


def detect_language(text: str) -> Lang:
    letters = _LETTER.findall(text)
    if letters:
        arabic = len(_ARABIC.findall(text))
        if arabic / len(letters) >= 0.3:
            return "ur"
    words = re.findall(r"[a-z]+", text.lower())
    hits = sum(1 for w in words if w in _UR_LATN_STOP)
    if hits >= 2:
        return "ur-Latn"
    return "en"


class HeuristicLangId:
    def detect(self, text: str) -> Lang:
        return detect_language(text)


class CharNgramLangId:
    def __init__(self, path: str) -> None:
        import joblib

        self._pipe = joblib.load(f"{path}/model.joblib")

    def detect(self, text: str) -> Lang:
        return str(self._pipe.predict([text])[0])  # type: ignore[return-value]


def build_langid(settings) -> HeuristicLangId | CharNgramLangId:
    if settings.langid_detector == "charngram":
        return CharNgramLangId(settings.langid_model_path)
    return HeuristicLangId()
