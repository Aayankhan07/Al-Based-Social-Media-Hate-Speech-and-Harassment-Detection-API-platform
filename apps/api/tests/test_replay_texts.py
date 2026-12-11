import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "replay_texts", Path(__file__).parents[1] / "scripts" / "replay_texts.py"
)
rt = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rt)


class Resp:
    def __init__(self, status_code, headers=None):
        self.status_code = status_code
        self.headers = headers or {}


def test_read_texts(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text(
        'first line\n\n{"text": "from json"}\n{"text": ""}\n' + "x" * 10005 + "\n",
        encoding="utf-8",
    )
    texts = rt.read_texts(p)
    assert texts[:2] == ["first line", "from json"]
    assert len(texts) == 3 and len(texts[2]) == 10000


def test_replay_paces_and_backs_off():
    sleeps, codes = [], iter([200, 429, 200])

    def post(_text):
        code = next(codes)
        return Resp(code, {"Retry-After": "7"} if code == 429 else {})

    counts = rt.replay(["a", "b", "c"], post, rate_per_min=60, sleep=sleeps.append)
    assert counts == {"sent": 3, "ok": 2, "failed": 1}
    assert sleeps == [1.0, 7.0, 1.0, 1.0]
