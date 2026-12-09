import json

from moderation_ml.image.memes import (
    MemeRecord,
    read_memes,
    unify_hateful_memes,
    write_meme_manifest,
    write_memes,
)


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_unify_hateful_memes(tmp_path):
    root = tmp_path / "hateful_memes"
    root.mkdir()
    _jsonl(
        root / "train.jsonl",
        [
            {"id": 1, "img": "img/00001.png", "label": 1, "text": "they are animals"},
            {"id": 2, "img": "img/00002.png", "label": 0, "text": "cute dog"},
        ],
    )
    _jsonl(root / "dev_seen.jsonl", [{"id": 3, "img": "img/00003.png", "label": 0, "text": ""}])
    _jsonl(root / "test_unseen.jsonl", [{"id": 4, "img": "img/00004.png", "text": "x"}])
    recs = unify_hateful_memes(root)
    assert [(r.id, r.label, r.split) for r in recs] == [
        ("hateful_memes:1", "hate", "train"),
        ("hateful_memes:2", "neutral", "train"),
        ("hateful_memes:3", "neutral", "dev"),
    ]
    assert recs[0].image == "hateful_memes/img/00001.png"
    assert recs[0].source_label == "1"


def test_roundtrip_and_manifest(tmp_path):
    recs = [MemeRecord(id="a", dataset="d", image="d/a.png", label="hate", split="train")]
    write_memes(tmp_path / "m.jsonl", recs)
    assert read_memes(tmp_path / "m.jsonl") == recs
    h1 = write_meme_manifest(tmp_path / "m.sha256", recs)
    recs[0].label = "neutral"
    assert write_meme_manifest(tmp_path / "m2.sha256", recs) != h1
