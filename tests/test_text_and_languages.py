import pytest

from nvg.languages import LanguageError, normalize_language
from nvg.text import chunk_text, clean_text


@pytest.mark.parametrize(
    ("value", "expected"),
    [("nl", "nl"), ("NL", "nl"), ("nl-BE", "nl"), ("fr_FR", "fr"), ("Dutch", "nl"),
     ("Français", "fr"), ("English", "en"), (" en ", "en"), ("Nederlands", "nl")],
)  # fmt: skip
def test_normalize_language(value, expected):
    assert normalize_language(value) == expected


@pytest.mark.parametrize("value", ["de", "", None, "nan", "klingon"])
def test_normalize_language_rejects(value):
    with pytest.raises(LanguageError):
        normalize_language(value)


def test_clean_text_normalizes():
    assert clean_text("  Hello…   “world” ...  ") == 'Hello… "world" …'
    assert clean_text("a\x07b") == "ab"
    assert clean_text(None) == ""
    assert clean_text("nan") == ""
    assert clean_text("Ça va ?") == "Ça va ?"  # French spacing kept


def test_chunk_short_text_is_one_chunk():
    assert chunk_text("Hello there. How are you?", 250) == ["Hello there. How are you?"]


def test_chunk_respects_limit_and_keeps_all_words():
    text = " ".join(f"This is sentence number {i}." for i in range(40))
    chunks = chunk_text(text, 100)
    assert all(len(c) <= 100 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_chunk_splits_long_sentence_at_commas_then_words():
    text = ", ".join(["a fairly long clause about foxes"] * 12) + "."
    chunks = chunk_text(text, 80)
    assert len(chunks) > 1 and all(len(c) <= 80 for c in chunks)
    nospace = "x" * 300
    assert all(len(c) <= 50 for c in chunk_text(nospace, 50))


def test_chunk_keeps_closing_quotes():
    chunks = chunk_text('He said "Stop!" Then he left.', 20)
    assert chunks[0].endswith('"Stop!"')
