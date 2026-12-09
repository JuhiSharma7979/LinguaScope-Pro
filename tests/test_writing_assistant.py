
import pytest

from writing_assistant import (
    check_writing,
    clean_draft,
    create_email,
    improve_tone,
)


def test_clean_draft_removes_extra_spaces():
    assert clean_draft("  Hello    world  ") == "Hello world"


def test_email_contains_subject_and_details():
    email = create_email(
        purpose="Email to a teacher",
        recipient="Professor Sharma",
        key_details="I would like to request an extension for my assignment.",
        sender_name="Student",
    )

    assert "Subject:" in email
    assert "Professor Sharma" in email
    assert "extension" in email
    assert "Student" in email


def test_email_requires_details():
    with pytest.raises(ValueError):
        create_email(
            purpose="Email to a teacher",
            recipient="Professor Sharma",
            key_details="   ",
        )


def test_invalid_email_type():
    with pytest.raises(ValueError):
        create_email(
            purpose="Unknown",
            recipient="Teacher",
            key_details="Please help me.",
        )


def test_polite_tone():
    result = improve_tone("Give me the notes", tone="Polite")

    assert "Could you please provide me" in result


def test_professional_tone():
    result = improve_tone(
        "hey, I can't come. thanks",
        tone="Professional",
    )

    assert "Hello" in result
    assert "cannot" in result
    assert "Thank you" in result


def test_concise_tone():
    result = improve_tone(
        "I am writing to inform you that the class is cancelled.",
        tone="Concise",
    )

    assert "Please note that" in result


def test_empty_message_raises_error():
    with pytest.raises(ValueError):
        improve_tone("  ", tone="Polite")


def test_repeated_spaces_are_reported():
    suggestions = check_writing("Hello  world.")

    assert any("repeated spaces" in item for item in suggestions)


def test_repeated_words_are_reported():
    suggestions = check_writing("This is is a test.")

    assert any("Repeated word" in item for item in suggestions)


def test_empty_review_text():
    suggestions = check_writing("")

    assert any("enter some text" in item for item in suggestions)


def test_non_string_input():
    with pytest.raises(TypeError):
        clean_draft(123)