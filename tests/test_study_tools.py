
import pytest

from study_tools import (
    split_sentences,
    extract_vocabulary,
    make_flashcards,
    make_quiz,
)


def test_split_sentences():
    result = split_sentences("Hello world. How are you?")
    assert result == ["Hello world.", "How are you?"]


def test_extract_vocabulary():
    result = extract_vocabulary(
        "Machine learning studies data. Machine learning uses data.",
        limit=5,
    )
    words = [word for word, count in result]

    assert "machine" in words
    assert "learning" in words


def test_flashcards_from_term_definition():
    result = make_flashcards(
        "Python: A programming language.\n"
        "AI: Artificial Intelligence."
    )

    assert len(result) == 2
    assert result[0]["question"] == "What is Python?"
    assert result[0]["answer"] == "A programming language."


def test_flashcards_from_sentences():
    result = make_flashcards(
        "Machine learning finds patterns. "
        "Natural language processing works with text."
    )

    assert len(result) == 2
    assert result[0]["answer"] == "Machine learning finds patterns."


def test_make_quiz():
    result = make_quiz(
        "Machine learning uses data. "
        "Natural language processing studies language.",
        question_limit=2,
    )

    assert len(result) == 2
    assert "________" in result[0]["question"]
    assert result[0]["answer"]


def test_quiz_limit():
    result = make_quiz(
        "Python supports programming. "
        "Java supports programming. "
        "Machine learning uses data.",
        question_limit=1,
    )

    assert len(result) == 1


def test_empty_notes():
    assert make_flashcards("") == []
    assert make_quiz("") == []
    assert extract_vocabulary("") == []


def test_invalid_input_type():
    with pytest.raises(TypeError):
        make_flashcards(None)

    with pytest.raises(TypeError):
        make_quiz(None)

    with pytest.raises(TypeError):
        extract_vocabulary(None)


def test_invalid_limits():
    with pytest.raises(ValueError):
        make_quiz("Machine learning uses data.", 0)

    with pytest.raises(ValueError):
        extract_vocabulary("Machine learning uses data.", 0)