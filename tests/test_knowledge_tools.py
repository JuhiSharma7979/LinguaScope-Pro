
import pytest

from knowledge_tools import (
    create_note,
    load_notes,
    save_notes,
    search_notes,
    delete_note,
    notes_to_text,
)


def sample_notes():
    return [
        create_note(
            "Python Functions",
            "Programming",
            "A function is a reusable block of code.",
        ),
        create_note(
            "English Vocabulary",
            "Language Learning",
            "Learn a few new words every day.",
        ),
    ]


def test_create_note():
    note = create_note("Study Plan", "Personal", "Study for one hour.")

    assert note["title"] == "Study Plan"
    assert note["category"] == "Personal"
    assert note["content"] == "Study for one hour."
    assert note["id"]


def test_empty_title_is_rejected():
    with pytest.raises(ValueError):
        create_note(" ", "Personal", "Some content")


def test_empty_content_is_rejected():
    with pytest.raises(ValueError):
        create_note("My Note", "Personal", " ")


def test_search_title():
    notes = sample_notes()

    result = search_notes(notes, "python")

    assert len(result) == 1
    assert result[0]["title"] == "Python Functions"


def test_search_content():
    notes = sample_notes()

    result = search_notes(notes, "reusable")

    assert len(result) == 1


def test_search_is_case_insensitive():
    notes = sample_notes()

    assert len(search_notes(notes, "ENGLISH")) == 1


def test_empty_search_returns_all_notes():
    notes = sample_notes()

    assert len(search_notes(notes, "")) == 2


def test_delete_note():
    notes = sample_notes()
    note_id = notes[0]["id"]

    result = delete_note(notes, note_id)

    assert len(result) == 1
    assert all(note["id"] != note_id for note in result)


def test_save_and_load_notes(tmp_path):
    file_path = tmp_path / "notes.json"
    notes = sample_notes()

    save_notes(notes, file_path)
    loaded = load_notes(file_path)

    assert len(loaded) == 2
    assert loaded[0]["title"] == notes[0]["title"]


def test_load_missing_file(tmp_path):
    file_path = tmp_path / "missing.json"

    assert load_notes(file_path) == []


def test_notes_to_text():
    notes = sample_notes()

    result = notes_to_text(notes)

    assert "Python Functions" in result
    assert "reusable block of code" in result
    assert "English Vocabulary" in result