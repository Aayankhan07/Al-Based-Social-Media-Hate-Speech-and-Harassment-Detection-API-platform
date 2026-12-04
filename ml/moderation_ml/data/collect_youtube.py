import argparse
import hashlib
import json
import os
import random
from pathlib import Path

SEED = 20261205
SEED_TERMS = Path(__file__).parent / "lexicons" / "seed_terms.txt"


def hash_author(author_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{author_id}".encode()).hexdigest()


def load_seed_terms(path: Path = SEED_TERMS) -> set[str]:
    # DECISION: '#' lines are comments so the committed file can carry instructions.
    lines = path.read_text("utf-8").splitlines()
    return {t.strip().lower() for t in lines if t.strip() and not t.lstrip().startswith("#")}


def select_candidates(
    comments: list[dict],
    seed_terms: set[str],
    target_n: int,
    slur_share: float = 0.5,
    seed: int = SEED,
) -> list[dict]:
    rng = random.Random(seed)
    hits = [c for c in comments if any(t in c["text"].lower() for t in seed_terms)]
    rest = [c for c in comments if c not in hits]
    rng.shuffle(hits)
    rng.shuffle(rest)
    n_hits = min(len(hits), int(target_n * slur_share))
    return hits[:n_hits] + rest[: target_n - n_hits]


def fetch_comments(api_key: str, channel_ids: list[str], per_channel: int) -> list[dict]:
    from googleapiclient.discovery import build

    yt = build("youtube", "v3", developerKey=api_key)
    out = []
    for ch in channel_ids:
        vids = (
            yt.search()
            .list(part="id", channelId=ch, maxResults=10, order="date", type="video")
            .execute()
        )
        for item in vids.get("items", []):
            vid = item["id"]["videoId"]
            req = yt.commentThreads().list(
                part="snippet", videoId=vid, maxResults=100, textFormat="plainText"
            )
            while req and len(out) < per_channel * len(channel_ids):
                res = req.execute()
                for t in res.get("items", []):
                    s = t["snippet"]["topLevelComment"]["snippet"]
                    out.append(
                        {
                            "text": s["textDisplay"],
                            "video_id": vid,
                            "author_id": s.get("authorChannelId", {}).get("value", ""),
                        }
                    )
                req = yt.commentThreads().list_next(req, res)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--channels", type=Path, required=True)
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--out", type=Path, default=Path("data/raw/own/candidates.jsonl"))
    a = p.parse_args(argv)
    api_key, salt = os.environ["YOUTUBE_API_KEY"], os.environ["AUTHOR_SALT"]
    terms = load_seed_terms()
    channels = [c.strip() for c in a.channels.read_text().splitlines() if c.strip()]
    raw = fetch_comments(api_key, channels, per_channel=a.n)
    chosen = select_candidates(raw, terms, a.n)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for i, c in enumerate(chosen):
            row = {
                "id": f"own:{i}",
                "text": c["text"],
                "video_id": c["video_id"],
                "author_hash": hash_author(c["author_id"], salt),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(len(chosen), "candidates ->", a.out)


if __name__ == "__main__":
    main()
