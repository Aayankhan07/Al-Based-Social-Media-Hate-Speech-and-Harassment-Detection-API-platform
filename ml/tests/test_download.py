from moderation_ml.data.download import SOURCES, download


def test_sources_known():
    assert set(SOURCES) == {
        "davidson",
        "hatexplain",
        "jigsaw",
        "jigsaw_bias",
        "hocurdu",
        "ruold",
        "instagram_sessions",
        "ruhsold",
        "urdu_abusive",
        "hs_urdu",
    }


def test_download_skips_existing(tmp_path, monkeypatch):
    target = tmp_path / "davidson" / "labeled_data.csv"
    target.parent.mkdir()
    target.write_text("x")
    called = []
    monkeypatch.setitem(
        SOURCES, "davidson", {"files": ["labeled_data.csv"], "fetch": lambda d: called.append(d)}
    )
    assert download("davidson", tmp_path) == target.parent
    assert called == []


def test_extract_all_unpacks_nested_zips(tmp_path):
    import zipfile

    from moderation_ml.data.download import extract_all

    inner = tmp_path / "train.csv.zip"
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("train.csv", "id,comment_text\n1,hi\n")
    outer = tmp_path / "competition.zip"
    with zipfile.ZipFile(outer, "w") as z:
        z.write(inner, "train.csv.zip")
    inner.unlink()
    extract_all(tmp_path)
    assert (tmp_path / "train.csv").read_text().startswith("id,comment_text")
    assert not list(tmp_path.glob("*.zip"))


def test_instagram_sessions_is_a_manual_step(tmp_path):
    import pytest

    with pytest.raises(SystemExit, match="dataset authors"):
        download("instagram_sessions", tmp_path)
