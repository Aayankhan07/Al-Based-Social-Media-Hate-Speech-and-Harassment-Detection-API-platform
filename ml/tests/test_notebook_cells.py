import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("nbformat")
NB = Path(__file__).resolve().parents[1] / "notebooks" / "make_notebook.py"


def _cells() -> list[tuple[str, str]]:
    spec = importlib.util.spec_from_file_location("make_notebook", NB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CELLS


def test_training_steps_in_notebook():
    src = "\n".join(s for _, s in _cells())
    assert "pip install -q --no-deps -e apps/api" in src and "tokenizers<1" in src
    assert "--augment adversarial" in src and "processed-v3" in src
    assert "xlm-roberta-base" in src and "cardiffnlp/twitter-xlm-roberta-base" in src
    assert 'm["robustness"]' in src and 'm["bias"]["templates"]' in src


def test_notebook_never_writes_where_the_live_api_reads():
    src = "\n".join(s for _, s in _cells())
    artifact_uploads = [
        x for x in src.split("api.upload_") if "ARTIFACT_REPO" in x.split("\n\n")[0]
    ]
    assert artifact_uploads
    for upload in artifact_uploads[1:]:
        call = upload.split("repo_id=ARTIFACT_REPO")[0]
        assert 'path_in_repo="candidates/' in call or 'path_in_repo=f"candidates/' in call


def test_code_cells_compile():
    for kind, src in _cells():
        if kind == "code":
            compile(src, "cell", "exec")
