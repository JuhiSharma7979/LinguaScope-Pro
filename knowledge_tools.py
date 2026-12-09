import uuid

import json
from pathlib import Path
from datetime import datetime


# Notes will be saved in a JSON file inside the data folder.
DATA_FILE = Path(__file__).parent / "data" / "knowledge_notes.json"


def load_notes(file_path=DATA_FILE):
    """Load saved notes from a JSON file."""
    path = Path(file_path)

    if not path.exists():
        return []

    try:
        with path.open("r", encoding="utf-8") as file:
            notes = json.load(file)

        return notes if isinstance(notes, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def save_notes(notes, file_path=DATA_FILE):
    """Save notes so they remain available after restarting the app."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(notes, file, ensure_ascii=False, indent=4)


def create_note(title, category, content):
    """Create a note after checking the required information."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Please enter a note title.")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Please enter some note content.")

    if not isinstance(category, str) or not category.strip():
        raise ValueError("Please select a category.")

    return {
        "id": uuid.uuid4().hex[:12],
        "title": title.strip(),
        "category": category.strip(),
        "content": content.strip(),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def search_notes(notes, query):
    """Search note titles, categories, and content."""
    query = query.strip().casefold()

    if not query:
        return list(notes)

    return [
        note for note in notes
        if query in note.get("title", "").casefold()
        or query in note.get("category", "").casefold()
        or query in note.get("content", "").casefold()
    ]


def delete_note(notes, note_id):
    """Return all notes except the selected note."""
    return [note for note in notes if note.get("id") != note_id]


def notes_to_text(notes):
    """Convert notes into a readable text document for downloading."""
    sections = []

    for note in notes:
        sections.append(
            f"Title: {note.get('title', '')}\n"
            f"Category: {note.get('category', '')}\n"
            f"Created: {note.get('created_at', '')}\n\n"
            f"{note.get('content', '')}\n"
            f"{'=' * 40}"
        )

    return "\n\n".join(sections)