
import pytest

from text_tools import (
    clean_text,
    extract_keywords,
    get_text_metrics,
    split_sentences,
    summarize_text,
)


def test_split_sentences():
    text = "Python is useful. NLP is interesting!"
    result = split_sentences(text)

    assert len(result) == 2
    assert result[0] == "Python is useful."


def test_clean_text_removes_extra_spaces():
    result = clean_text("Hello    world.\n\n\nThis is   a test.")

    assert result == "Hello world.\n\nThis is a test."


def test_clean_text_repairs_hyphenated_line_break():
    result = clean_text("infor-\nmation")

    assert result == "information"


def test_extract_keywords_returns_frequent_words():
    text = (
        "Python helps students. "
        "Python helps developers. "
        "Python is useful."
    )

    result = extract_keywords(text, top_n=3)
    words = [word for word, count in result]

    assert "python" in words
    assert result[0][0] == "python"


def test_summarize_text_returns_text():
    text = (
        "Python is a programming language. "
        "Students use Python for data analysis. "
        "Data analysis helps find patterns. "
        "Python is popular in machine learning."
    )

    summary = summarize_text(text, sentence_count=2)

    assert isinstance(summary, str)
    assert summary
    assert len(split_sentences(summary)) <= 2


def test_short_text_is_preserved_by_summarizer():
    text = "Python is useful. NLP is interesting."

    assert summarize_text(text, sentence_count=3) == text


def test_empty_summary_input():
    assert summarize_text("   ", sentence_count=2) == ""


def test_text_metrics():
    metrics = get_text_metrics("Hello world. This is a test.")

    assert metrics["words"] == 6
    assert metrics["sentences"] == 2
    assert metrics["characters"] == len("Hello world. This is a test.")


def test_invalid_keyword_count():
    with pytest.raises(ValueError):
        extract_keywords("Python is useful.", top_n=0)


def test_non_string_input():
    with pytest.raises(TypeError):
        clean_text(123)