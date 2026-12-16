import pytest

from moderation_api.normalize import OffsetMap, normalize, normalize_with_map


def test_identity_for_plain_text():
    text, m = normalize_with_map("hello friend")
    assert text == "hello friend"
    assert m.to_original(0, 5) == (0, 5)
    assert m.to_original(6, 12) == (6, 12)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("ka​fir﻿", "kafir"),  # zero-width and BOM removed
        ("a\tb\rc", "a b c"),  # tab/CR become spaces, other controls vanish
        ("a\x00b\nc", "ab\nc"),  # newline kept
        ("aa\x0bbb\x0ccc\x85dd\x1fee", "aa bb cc dd ee"),  # whitespace-like controls become spaces
        ("Ａﬁ", "Afi"),  # NFKC: fullwidth A, fi ligature
        ("аnd \U0001f170nd ⭕k", "and and ok"),  # Cyrillic and letter emoji
        ("\U0001f170️nd", "and"),  # emoji variation selector removed
        ("soooooo good!!!!!!", "sooo good!!!"),  # runs of 4+ collapse to 3
        ("id10t sh!t", "idiot shit"),  # leetspeak inside words
        ("idiot!! 2024 5", "idiot!! 2024 5"),  # trailing ! and digit-only tokens kept
        ("hi @bob see https://x.co/a and www.y.com #tag", "hi  see  and  tag"),
        ("mail me a@b.com", "mail me aab.com"),  # mid-word @ is not a mention
        ("كتاب ي ه", "کتاب ی ہ"),
        ("بَہتـ", "بہت"),  # tashkeel and tatweel
        ("ﺏہت", "بہت"),  # presentation form via NFKC
    ],
)
def test_steps(raw, expected):
    assert normalize(raw) == expected


def test_span_maps_back_over_removed_characters():
    original = "you are a ka​fir!"
    text, m = normalize_with_map(original)
    start = text.index("kafir")
    s, e = m.to_original(start, start + len("kafir"))
    assert original[s:e] == "ka​fir"


def test_span_maps_back_over_collapsed_run():
    original = "so baaaaaad"
    text, m = normalize_with_map(original)
    assert text == "so baaad"
    assert m.to_original(3, 8) == (3, 11)


def test_empty_span_and_bounds():
    _, m = normalize_with_map("ab")
    assert m.to_original(2, 2) == (2, 2)
    assert m.to_original(0, 0) == (0, 0)
    with pytest.raises(ValueError):
        m.to_original(1, 3)


def test_offset_map_is_plain_data():
    m = OffsetMap(starts=(0, 2), ends=(2, 3), original_length=3)
    assert len(m) == 2 and m.to_original(0, 2) == (0, 3)


def test_empty_text():
    text, m = normalize_with_map("")
    assert text == "" and len(m) == 0
    assert m.to_original(0, 0) == (0, 0)


def test_deletion_at_start_and_end():
    original = "\u200bab\u200b"
    text, m = normalize_with_map(original)
    assert text == "ab"
    assert m.to_original(0, 2) == (1, 3)
    assert m.to_original(2, 2) == (4, 4)  # empty span past the end maps to original length


def test_offsets_are_code_points():
    original = "\U0001f600 you kafir"  # astral emoji is one code point (two UTF-16 units)
    text, m = normalize_with_map(original)
    s, e = m.to_original(text.index("kafir"), len(text))
    assert (s, e) == (original.index("kafir"), len(original)) == (6, 11)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("you are an i d i o t", "you are an idiot"),
        ("tu k u t t a hai", "tu kutta hai"),
        ("tu k.u.t.t.a hai", "tu kutta hai"),
        ("k-u-t-t-a", "kutta"),
        ("تو ک ت ا ہے", "تو کتا ہے"),
        ("ک_م_ی_ن_ے انسان", "کمینے انسان"),
        ("تم ب ی و ق و ف ہو", "تم بیوقوف ہو"),
        ("تم پاگلللل ہو", "تم پاگل ہو"),
        # Ordinary text with a few single letters stays as it is.
        ("y r u so late", "y r u so late"),
        ("u r a star", "u r a star"),
        ("plan A or B", "plan A or B"),
        ("1 2 3 4 5", "1 2 3 4 5"),
        ("didn't A.J.P. Taylor", "didn't A.J.P. Taylor"),
        ("اللہ و رسول", "اللہ و رسول"),
    ],
)
def test_spelled_out_words_are_joined(raw, expected):
    assert normalize(raw) == expected


def test_span_of_a_joined_word_covers_the_spelled_out_original():
    original = "tu k u t t a hai"
    text, m = normalize_with_map(original)
    i = text.index("kutta")
    s, e = m.to_original(i, i + 5)
    assert original[s:e] == "k u t t a"
