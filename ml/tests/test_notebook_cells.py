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


def test_phase2_steps_in_notebook():
    src = "\n".join(s for _, s in _cells())
    assert "pip install -q --no-deps -e apps/api" in src
    assert "--augment adversarial" in src
    assert "moderation-xlmr-checkpoint-{RUN_NAME}" in src
    assert 'm["robustness"]' in src and 'm["bias"]["templates"]' in src
    assert "processed-v3" in src
    # The notebook must never write to text/, which the live API reads.
    assert 'path_in_repo=f"candidates/{version}"' in src
    assert src.count("upload_folder(") == 2  # checkpoint backup and candidate


def test_code_cells_compile():
    for kind, src in _cells():
        if kind == "code":
            compile(src, "cell", "exec")
