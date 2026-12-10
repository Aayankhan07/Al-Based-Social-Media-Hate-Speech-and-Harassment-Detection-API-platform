import json

import pytest

from moderation_ml.image.memes import (
    MemeRecord,
    meme_kappa,
    merge_annotations,
    read_adjudicated,
    read_annotations,
    read_memes,
    split_memes,
    unify_hateful_memes,
    unpaired_files,
    write_disagreements,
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


def _csv(path, header, rows):
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


def test_merge_annotations_with_adjudication(tmp_path):
    _csv(
        tmp_path / "a.csv",
        "file,text,label,target_groups",
        [
            "img/1.jpg,they are dogs,hate,religion",
            "img/2.jpg,good morning,neutral,",
            "img/3.jpg,tu pagal hai,offensive,",
        ],
    )
    _csv(
        tmp_path / "b.csv",
        "file,text,label,target_groups",
        [
            "img/1.jpg,,hate,religion",
            "img/2.jpg,,neutral,",
            "img/3.jpg,,harassment,",
        ],
    )
    a, b = read_annotations(tmp_path / "a.csv"), read_annotations(tmp_path / "b.csv")
    recs, unresolved = merge_annotations(a, b)
    assert [r.id for r in recs] == ["own_memes:img/1.jpg", "own_memes:img/2.jpg"]
    assert unresolved == ["img/3.jpg"]
    assert recs[0].image == "own_memes/img/1.jpg"
    assert recs[0].text == "they are dogs"
    assert recs[0].target_groups == ["religion"]

    write_disagreements(tmp_path / "d.csv", a, b, unresolved)
    assert "img/3.jpg,offensive,harassment," in (tmp_path / "d.csv").read_text(encoding="utf-8")
    recs, unresolved = merge_annotations(a, b, adjudicated={"img/3.jpg": "harassment"})
    assert unresolved == []
    assert {r.id: r.label for r in recs}["own_memes:img/3.jpg"] == "harassment"


def test_invalid_label_rejected(tmp_path):
    _csv(tmp_path / "a.csv", "file,text,label,target_groups", ["img/1.jpg,x,rude,"])
    with pytest.raises(ValueError, match="rude"):
        read_annotations(tmp_path / "a.csv")


def test_kappa_and_split():
    a = {f"f{i}": {"label": lbl} for i, lbl in enumerate(["hate", "neutral"] * 10)}
    assert meme_kappa(a, a)["hate"] == 1.0
    recs = [
        MemeRecord(
            id=f"own_memes:{i}",
            dataset="own_memes",
            image=f"own_memes/{i}.jpg",
            label="hate" if i % 2 else "neutral",
        )
        for i in range(50)
    ]
    out = split_memes(recs)
    counts = {s: sum(r.split == s for r in out) for s in ("train", "dev", "test")}
    assert counts == {"train": 30, "dev": 10, "test": 10}
    assert split_memes(recs)[0].split == out[0].split  # deterministic


def test_read_adjudicated_keeps_filled_finals(tmp_path):
    assert read_adjudicated(tmp_path / "missing.csv") == {}
    p = tmp_path / "d.csv"
    p.write_text(
        "file,label_a,label_b,final\nimg/3.jpg,offensive,harassment,harassment\n"
        "img/4.jpg,hate,neutral,\n",
        encoding="utf-8",
    )
    assert read_adjudicated(p) == {"img/3.jpg": "harassment"}


def test_read_adjudicated_rejects_unknown_label(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text(
        "file,label_a,label_b,final\nimg/3.jpg,offensive,harassment,harasment\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="harasment"):
        read_adjudicated(p)


def test_partial_adjudication_survives_rewrite(tmp_path):
    a = {
        "img/3.jpg": {"text": "", "label": "offensive", "target_groups": []},
        "img/4.jpg": {"text": "", "label": "hate", "target_groups": ["religion"]},
    }
    b = {
        "img/3.jpg": {"text": "", "label": "harassment", "target_groups": []},
        "img/4.jpg": {"text": "", "label": "neutral", "target_groups": []},
    }
    p = tmp_path / "d.csv"
    write_disagreements(p, a, b, ["img/3.jpg", "img/4.jpg"])
    # Third person fills only img/3.jpg, then the CLI rewrites the file.
    p.write_text(
        "file,label_a,label_b,final\nimg/3.jpg,offensive,harassment,harassment\n"
        "img/4.jpg,hate,neutral,\n",
        encoding="utf-8",
    )
    adjudicated = read_adjudicated(p)
    write_disagreements(p, a, b, ["img/3.jpg", "img/4.jpg"], adjudicated)
    assert p.read_text(encoding="utf-8").splitlines() == [
        "file,label_a,label_b,final",
        "img/3.jpg,offensive,harassment,harassment",
        "img/4.jpg,hate,neutral,",
    ]


def test_unpaired_files():
    a = {"1.png": {}, "2.png": {}}
    b = {"2.png": {}, "3.png": {}, "4.png": {}}
    assert unpaired_files(a, b) == (["1.png"], ["3.png", "4.png"])
