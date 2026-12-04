import re
import unicodedata


def dedupe_key(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"https?://\S+|@\w+", " ", t)
    return re.sub(r"\s+", " ", t).strip()
