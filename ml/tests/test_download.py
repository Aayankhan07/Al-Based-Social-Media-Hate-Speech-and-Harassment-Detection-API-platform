from moderation_ml.data.download import SOURCES, download


def test_sources_known():
    assert set(SOURCES) == {"davidson", "hatexplain", "jigsaw", "jigsaw_bias", "hocurdu", "ruold"}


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
