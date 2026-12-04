from moderation_ml.data.collect_youtube import hash_author, load_seed_terms, select_candidates


def test_hash_author_salted():
    assert hash_author("u1", "s1") != hash_author("u1", "s2")
    assert len(hash_author("u1", "s1")) == 64


def test_select_candidates_oversamples_lexicon_hits():
    comments = [{"text": f"plain {i}"} for i in range(100)] + [
        {"text": f"kafir {i}"} for i in range(20)
    ]
    out = select_candidates(comments, {"kafir"}, target_n=40, slur_share=0.5)
    hits = sum(1 for c in out if "kafir" in c["text"])
    assert len(out) == 40 and hits == 20


def test_seed_terms_skip_comments(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("# header\nFoo\n\n bar \n", encoding="utf-8")
    assert load_seed_terms(p) == {"foo", "bar"}
