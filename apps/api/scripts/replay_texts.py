"""Send texts to POST /v1/moderate/text at a steady rate.

Used by the owner to fill the review queue and the shadow window (Phase 3 exit cycle) with
collected public comments. Lines are plain text or JSONL objects with a "text" field; each is
sent once. The API key comes from MODERATION_API_KEY. Needs httpx (installed with ".[dev]").

    MODERATION_API_KEY=mk_live_... python scripts/replay_texts.py \
        --file ../../data/raw/replay.txt --base-url https://<space>.hf.space --rate 50 --limit 1200
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

MAX_CHARS = 10000


def read_texts(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        text = json.loads(line).get("text", "") if line.startswith("{") else line
        if text.strip():
            out.append(text[:MAX_CHARS])
    return out


def replay(
    texts: list[str],
    post: Callable[[str], object],
    rate_per_min: float,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    counts = {"sent": 0, "ok": 0, "failed": 0}
    interval = 60.0 / rate_per_min
    for text in texts:
        r = post(text)
        counts["sent"] += 1
        counts["ok" if r.status_code == 200 else "failed"] += 1
        if r.status_code == 429:
            sleep(float(r.headers.get("Retry-After", "1")))
        sleep(interval)
    return counts


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--rate", type=float, default=50.0, help="requests per minute (key default: 60)")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    key = os.environ.get("MODERATION_API_KEY")
    if not key:
        sys.exit("set MODERATION_API_KEY")
    import httpx

    texts = read_texts(a.file)[: a.limit]
    with httpx.Client(
        base_url=a.base_url.rstrip("/"), headers={"Authorization": f"Bearer {key}"}, timeout=30
    ) as client:
        counts = replay(texts, lambda t: client.post("/v1/moderate/text", json={"text": t}), a.rate)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
