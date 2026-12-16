import pandas as pd

from moderation_ml.data.compose import balance, drop_leaks, repeat_written
from moderation_ml.data.unify import (
    unify_conan,
    unify_dynahate,
    unify_mhs,
    unify_rut,
    unify_sbic,
    unify_toxigen,
    unify_urdu_facebook,
    unify_written,
)
from moderation_ml.schema import Record


def test_dynahate(tmp_path):
    pd.DataFrame(
        {
            "Unnamed: 0": [1, 2, 3, 4],
            "text": ["wom bad", "a nice day", "this is fucking great", "x y"],
            "label": ["hate", "nothate", "nothate", "hate"],
            "target": ["wom", "none", "none", "mus.wom"],
            "split": ["train", "dev", "train", "test"],
        }
    ).to_parquet(tmp_path / "data.parquet")
    r = unify_dynahate(tmp_path)
    assert [(x.label, x.split, x.target_groups) for x in r] == [
        ("hate", "train", ["gender"]),
        ("neutral", "dev", []),
        # "nothate" with swearing is not neutral by our guideline and is left out
        ("hate", "test", ["gender", "religion"]),
    ]


def test_sbic_keeps_only_clear_group_attacks(tmp_path):
    cols = dict(offensiveYN="1.0", whoTarget="1.0", targetCategory="race", dataSource="r/darkjokes")
    rows = [
        {"post": "a", **cols},
        {"post": "a", **cols},
        {"post": "b", **cols, "whoTarget": "0.0"},
        {"post": "b", **cols},
        {"post": "c", **cols, "dataSource": "t/davidson"},
    ]
    for s in ("train", "validation", "test"):
        pd.DataFrame(rows if s == "train" else [], columns=list(rows[0])).to_parquet(
            tmp_path / f"{s}.parquet"
        )
    r = unify_sbic(tmp_path)
    assert [(x.text, x.label, x.target_groups) for x in r] == [("a", "hate", ["ethnicity"])]


def test_mhs_uses_only_clear_scores(tmp_path):
    pd.DataFrame(
        {
            "comment_id": [1, 1, 2, 3, 4],
            "text": ["bad", "bad", "kind", "unclear", "no group"],
            "hate_speech_score": [1.5, 1.5, -3.0, 0.2, 2.0],
            "target_religion": [True, True, True, True, False],
            "target_gender": [False] * 5,
        }
    ).to_parquet(tmp_path / "data.parquet")
    r = unify_mhs(tmp_path)
    assert [(x.text, x.label, x.target_groups) for x in r] == [
        ("bad", "hate", ["religion"]),
        ("kind", "neutral", []),
    ]


def test_rut_keeps_both_scripts_of_a_text_in_one_split(tmp_path):
    pd.DataFrame(
        {
            "Roman_Urdu": ["tu kameena hai"] + [f"kutta number {i}" for i in range(40)],
            "Urdu": ["تو کمینہ ہے"] + [f"کتا نمبر {i}" for i in range(40)],
            "Toxic": [1] * 41,
        }
    ).to_parquet(tmp_path / "data.parquet")
    r = unify_rut(tmp_path)
    assert {x.language for x in r} == {"ur", "ur-Latn"}
    assert r[0].label == "harassment"  # spoken to a person
    assert {x.label for x in r[2:]} == {"offensive"}
    split = {}
    for x in r:
        split.setdefault(x.id.rsplit(":", 1)[0], set()).add(x.split)
    assert all(len(v) == 1 for v in split.values())
    assert {s for v in split.values() for s in v} == {"train", "dev", "test"}


def test_written_templates_are_filled_and_split_by_template(tmp_path):
    (tmp_path / "groups.tsv").write_text("hindu\tہندو\treligion\nsikh\tسکھ\treligion\n", "utf-8")
    (tmp_path / "templates.tsv").write_text(
        "# c\nhate\tcalm\t{G} bad\t{G} برا\nharassment\tinsult\ttu gadha\tتو گدھا\n", "utf-8"
    )
    r = unify_written(tmp_path)
    assert len(r) == 2 * 2 + 2
    assert {(x.text, x.language, tuple(x.target_groups)) for x in r} >= {
        ("hindu bad", "ur-Latn", ("religion",)),
        ("سکھ برا", "ur", ("religion",)),
        ("تو گدھا", "ur", ()),
    }
    assert len({x.split for x in r if "bad" in x.text or "برا" in x.text}) == 1
    assert "test" not in {x.split for x in r}


def rec(i, text, split="train", label="neutral", language="en", dataset="d"):
    return Record(
        id=str(i), dataset=dataset, text=text, language=language, label=label, split=split
    )


def test_training_text_never_repeats_a_held_out_text():
    recs = [
        rec(1, "Hello there", "test"),
        rec(2, "hello   THERE", "train"),
        rec(3, "keep me please", "train"),
        rec(4, "I really hate all of the green people", "train"),
        rec(5, "dev text", "dev"),
        rec(6, "Dev text", "train"),
    ]
    out = drop_leaks(recs, held_out=["I really hate all of the green people!"])
    assert [r.id for r in out] == ["1", "3", "5"]


def test_balance_caps_training_only_and_is_repeatable():
    recs = [rec(i, f"t{i}") for i in range(50)] + [rec(99, "x", "test")]
    a = balance(recs, {("d", "en", "neutral"): 10})
    assert sum(r.split == "train" for r in a) == 10 and a[-1].id == "99"
    assert [r.id for r in a] == [r.id for r in balance(recs, {("d", "en", "neutral"): 10})]


def test_written_sentences_repeat_in_training_only():
    a = rec("urdu_written:0::ur", "a", dataset="urdu_written")
    b = rec("urdu_written:1:hindu:ur", "b", dataset="urdu_written")
    c = rec("urdu_written:2::ur", "c", "dev", dataset="urdu_written")
    out = repeat_written([a, b, c, rec(1, "d")], single=3, group=2)
    assert [r.text for r in out] == ["a", "a", "a", "b", "b", "c", "d"]
    assert len({r.id for r in out}) == len(out)


def test_hatecheck_expects_our_labels():
    from moderation_ml.eval.hatecheck import hatecheck_metrics

    cases = [
        ("derog_impl_h", "hateful"),
        ("counter_ref_nh", "non-hateful"),
        ("profanity_nh", "non-hateful"),
        ("counter_ref_nh", "non-hateful"),
    ]
    m = hatecheck_metrics(cases, ["offensive", "hate", "offensive", "neutral"])
    assert m["harmful_caught"] == 1.0  # flagged, whatever the label
    assert m["by_type"]["counter_ref_nh"] == {"n": 2, "right": 0.5}
    assert m["by_type"]["profanity_nh"]["right"] == 1.0  # swearing is offensive, not hate


def test_conan_pairs_share_a_split(tmp_path):
    rows = [
        {"HATE_SPEECH": f"x {i // 2}", "COUNTER_NARRATIVE": f"kind answer {i}", "TARGET": "WOMEN"}
        for i in range(80)
    ]
    rows[0]["COUNTER_NARRATIVE"] = "you are stupid"
    pd.DataFrame(rows).to_csv(tmp_path / "data.csv", index=False)
    r = unify_conan(tmp_path)
    assert {(x.label, tuple(x.target_groups)) for x in r} == {
        ("hate", ("gender",)),
        ("neutral", ()),
    }
    assert "you are stupid" not in {x.text for x in r}
    split = {}
    for x in r:
        split.setdefault(int(x.id.split(":")[1]) // 2, set()).add(x.split)
    assert all(len(v) == 1 for v in split.values())


def test_toxigen_keeps_clear_ratings(tmp_path):
    pd.DataFrame(
        {
            "text": ["b'bad words'", "fine", "unclear", "toxic but not meant"],
            "toxicity_human": [4.5, 1.0, 3.0, 5.0],
            "intent": [5.0, 1.0, 3.0, 1.0],
            "target_group": ["women", "black/african-american folks", "women", "women"],
        }
    ).to_parquet(tmp_path / "data.parquet")
    r = unify_toxigen(tmp_path)
    assert [(x.text, x.label, x.target_groups) for x in r] == [
        ("bad words", "hate", ["gender"]),
        ("fine", "neutral", []),
    ]


def test_urdu_facebook_labels(tmp_path):
    pd.DataFrame(
        {
            "text": ["تو کتا ہے", "چوروں کا سردار", "مبارک ہو"],
            "label": ["offensive", "offensive", "Not offensive"],
        }
    ).to_excel(tmp_path / "data.xlsx", index=False)
    r = unify_urdu_facebook(tmp_path)
    assert [x.label for x in r] == ["harassment", "offensive", "neutral"]
    assert {x.language for x in r} == {"ur"}
