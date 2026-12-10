import ast
import sys
from pathlib import Path

import moderation_api.normalize as nz
from moderation_api.normalize import load_variants, normalize


def test_variants_fold_to_canonical():
    assert normalize("Kaafir kafirr KAFEER, tm nahin") == "kafir kafir kafir, tum nahi"


def test_folding_undoes_repeats_and_star_masks():
    assert normalize("kafiiir ch*tiya bewak**f") == "kafir chutiya bewakoof"


def test_folding_leaves_other_words_alone():
    assert normalize("the cat sat, h*llo") == "the cat sat, h*llo"


def test_leet_then_fold():
    assert normalize("k4fir b3w4q00f") == "kafir bewakoof"


def test_lexicon_is_consistent():
    entries = load_variants()
    assert len(entries) >= 15
    seen: dict[str, str] = {}
    for e in entries:
        assert e.canonical == e.canonical.lower()
        for form in (e.canonical, *e.variants):
            assert form == form.lower() and form.isascii()
            assert seen.setdefault(form, e.canonical) == e.canonical, f"{form} in two entries"


def test_normalize_is_stdlib_only():
    """ml installs apps/api with --no-deps and imports this module (spec 05)."""
    tree = ast.parse(Path(nz.__file__).read_text(encoding="utf-8"))
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert {m.split(".")[0] for m in mods} <= set(sys.stdlib_module_names)
