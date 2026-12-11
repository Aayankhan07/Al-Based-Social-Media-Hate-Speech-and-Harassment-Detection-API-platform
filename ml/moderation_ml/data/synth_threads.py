"""Synthetic labelled conversation threads (docs/spec/06-thread-detector.md, Evaluation).

Built from labelled single messages, so each session has a known pattern, offenders and
target. That lets us measure the thread detector's pattern rules and offender attribution
without a session dataset. Messages come from the *test* split of the processed datasets, so
no session text was seen in training. Generated files hold real comments: they live under
data/ only (git-ignored); only the manifest is committed.
"""

import argparse
import hashlib
import random
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from moderation_ml.schema import Label, Record, read_jsonl

Pattern = Literal["none", "single_incident", "repeated_targeting", "pile_on"]
Structure = Literal["reply", "mention", "order"]
PATTERNS: tuple[Pattern, ...] = ("none", "single_incident", "repeated_targeting", "pile_on")
STRUCTURES: tuple[Structure, ...] = ("reply", "mention", "order")
# DECISION: positive = harassment only visible across the thread (spec 06 goal).
POSITIVE = {"repeated_targeting", "pile_on"}
SEED = 20261205
MAX_CHARS = 280  # DECISION: chat-length messages only
BASE_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


class SessionMessage(BaseModel):
    id: str
    author_id: str
    text: str
    reply_to: str | None = None
    timestamp: str | None = None
    source_label: Label = "neutral"  # label of the source record (for failure analysis)


class Session(BaseModel):
    id: str
    dataset: str
    language: str
    pattern: Pattern
    structure: Structure
    label: int  # 1 = harassment session (repeated_targeting or pile_on)
    target: str | None = None
    offenders: list[str] = []
    messages: list[SessionMessage]


@dataclass
class Pools:
    neutral: list[tuple[str, str]]
    abusive: list[tuple[str, str]]  # hate, harassment
    mild: list[tuple[str, str]]  # offensive


def build_pools(records: list[Record], split: str = "test", language: str | None = None) -> Pools:
    keep = [
        r
        for r in records
        if r.split == split
        and not r.uncertain
        and len(r.text) <= MAX_CHARS
        and (language is None or r.language == language)
    ]
    pools = Pools(
        neutral=[(r.text, r.label) for r in keep if r.label == "neutral"],
        abusive=[(r.text, r.label) for r in keep if r.label in ("hate", "harassment")],
        mild=[(r.text, r.label) for r in keep if r.label == "offensive"],
    )
    for name in ("neutral", "abusive", "mild"):
        if not getattr(pools, name):
            raise ValueError(f"no {name} messages (split={split}, language={language})")
    return pools


def synth_session(
    rng: random.Random,
    pools: Pools,
    pattern: Pattern,
    structure: Structure,
    sid: str,
    n_messages: int,
    language: str,
    dataset: str = "synthetic",
) -> Session:
    authors = [f"u{k}" for k in range(1, 10)]
    rng.shuffle(authors)
    victim, bystanders, others = authors[0], authors[1:3], authors[3:]
    if pattern == "repeated_targeting":
        offenders = others[:1]
        attackers = offenders * rng.randint(3, 5)
    elif pattern == "pile_on":
        offenders = others[: rng.randint(3, 5)]
        attackers = list(offenders)
        rng.shuffle(attackers)
    elif pattern == "single_incident":
        offenders = others[:1]
        attackers = list(offenders)
    else:
        offenders, attackers = [], []
    total = max(n_messages, len(attackers) + 2)
    slots = set(rng.sample(range(1, total), len(attackers)))  # message 1 is the victim's post
    queue = iter(attackers)
    t = BASE_TIME + timedelta(days=rng.randint(0, 300))
    msgs: list[SessionMessage] = []
    last_victim: str | None = None
    for i in range(total):
        # >= 1 minute apart: every message falls in its own minute
        t += timedelta(minutes=rng.randint(1, 3), seconds=rng.randint(0, 59))
        mid = f"m{i + 1}"
        if i in slots:
            author = next(queue)
            strong = pattern == "single_incident" or rng.random() < 0.5
            text, label = rng.choice(pools.abusive if strong else pools.mild)
            reply = last_victim if structure == "reply" else None
            if structure == "mention":
                text = f"@{victim} {text}"
        else:
            author = victim if i == 0 else rng.choice([victim, *bystanders])
            text, label = rng.choice(pools.neutral)
            earlier = [m.id for m in msgs if m.author_id != author]
            reply = rng.choice(earlier) if structure == "reply" and earlier else None
        msgs.append(
            SessionMessage(
                id=mid,
                author_id=author,
                text=text,
                reply_to=reply,
                timestamp=t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                source_label=label,
            )
        )
        if author == victim:
            last_victim = mid
    return Session(
        id=sid,
        dataset=dataset,
        language=language,
        pattern=pattern,
        structure=structure,
        label=int(pattern in POSITIVE),
        target=victim if attackers else None,
        offenders=sorted(offenders),
        messages=msgs,
    )


def synth_sessions(
    pools: Pools,
    n: int,
    seed: int = SEED,
    language: str = "en",
    min_messages: int = 6,
    max_messages: int = 30,
    dataset: str = "synthetic",
) -> list[Session]:
    """n sessions cycling through every pattern, then every structure (balanced)."""
    rng = random.Random(f"{seed}:{language}")
    out = []
    for i in range(n):
        pattern = PATTERNS[i % len(PATTERNS)]
        structure = STRUCTURES[(i // len(PATTERNS)) % len(STRUCTURES)]
        n_msgs = rng.randint(min_messages, max_messages)
        sid = f"synth-{language}-{i:05d}"
        out.append(synth_session(rng, pools, pattern, structure, sid, n_msgs, language, dataset))
    return out


def read_sessions(path: Path) -> list[Session]:
    with open(path, encoding="utf-8") as f:
        return [Session.model_validate_json(line) for line in f if line.strip()]


def write_sessions(path: Path, sessions: list[Session]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in sessions:
            f.write(s.model_dump_json() + "\n")


def write_session_manifest(path: Path, sessions: list[Session]) -> str:
    h = hashlib.sha256()
    for s in sorted(sessions, key=lambda s: s.id):
        h.update(f"{s.id}\t{s.pattern}\t{s.structure}\t{s.label}\t{len(s.messages)}\n".encode())
    digest = h.hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{digest}  {len(sessions)} sessions\n")
    return digest


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Build synthetic labelled thread sessions")
    p.add_argument("--records", type=Path, nargs="+", required=True)
    p.add_argument("--languages", nargs="+", default=["en", "ur", "ur-Latn"])
    p.add_argument("--n-per-language", type=int, default=400)
    p.add_argument("--split", default="test")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, default=Path("data/processed/threads/synthetic.jsonl"))
    p.add_argument(
        "--manifest", type=Path, default=Path("ml/data/manifests/synthetic_threads.sha256")
    )
    a = p.parse_args(argv)
    records = [r for f in a.records for r in read_jsonl(f)]
    sessions: list[Session] = []
    for lang in a.languages:
        try:
            pools = build_pools(records, a.split, lang)
        except ValueError as e:
            print(f"skip {lang}: {e}")
            continue
        print(
            f"{lang}: pools neutral={len(pools.neutral)} abusive={len(pools.abusive)} "
            f"mild={len(pools.mild)}"
        )
        sessions += synth_sessions(pools, a.n_per_language, a.seed, lang)
    if not sessions:
        sys.exit("no sessions generated")
    write_sessions(a.out, sessions)
    print(f"{len(sessions)} sessions, manifest {write_session_manifest(a.manifest, sessions)[:12]}")


if __name__ == "__main__":
    main()
