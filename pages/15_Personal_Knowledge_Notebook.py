
import streamlit as st

from knowledge_tools import (
    load_notes,
    save_notes,
    create_note,
    search_notes,
    delete_note,
    notes_to_text,
)


st.set_page_config(
    page_title="Personal Knowledge Notebook",
    page_icon="",
    layout="wide",
)

st.title(" Personal Knowledge Notebook")
st.write(
    "Save your college notes, programming concepts, vocabulary, "
    "ideas, and important reminders in one place."
)

# Load saved notes from the local JSON file.
if "knowledge_notes" not in st.session_state:
    st.session_state.knowledge_notes = load_notes()

notes = st.session_state.knowledge_notes

# Add a note
st.subheader("️ Write a New Note")

with st.form("create_knowledge_note", clear_on_submit=True):
    title = st.text_input(
        "Note title",
        placeholder="Example: Python Functions",
    )

    category = st.selectbox(
        "Choose a category",
        [
            "College Notes",
            "Programming",
            "Language Learning",
            "Personal",
            "Reminders",
            "Ideas",
            "Other",
        ],
    )

    content = st.text_area(
        "Write your note",
        placeholder="Write the information you want to remember...",
        height=160,
    )

    submitted = st.form_submit_button("Save Note")

    if submitted:
        try:
            new_note = create_note(title, category, content)
            updated_notes = [new_note] + notes

            save_notes(updated_notes)
            st.session_state.knowledge_notes = updated_notes

            st.success("Your note has been saved.")
            st.rerun()

        except ValueError as error:
            st.error(str(error))

st.divider()

# Search notes
st.subheader(" Find Your Notes")

query = st.text_input(
    "Search by title, category, or words inside a note",
    placeholder="Example: Python, grammar, exam...",
)

filtered_notes = search_notes(notes, query)

st.caption(
    f"Showing {len(filtered_notes)} of {len(notes)} saved notes."
)

if filtered_notes:
    for note in filtered_notes:
        with st.expander(
            f" {note.get('title', 'Untitled')} "
            f"— {note.get('category', 'Other')}"
        ):
            st.caption(f"Created: {note.get('created_at', '')}")
            st.write(note.get("content", ""))

            note_id = note.get("id", "")

            # Edit an existing note
            with st.form(f"edit_note_{note_id}"):
                edited_title = st.text_input(
                    "Edit title",
                    value=note.get("title", ""),
                    key=f"title_{note_id}",
                )

                categories = [
                    "College Notes",
                    "Programming",
                    "Language Learning",
                    "Personal",
                    "Reminders",
                    "Ideas",
                    "Other",
                ]

                old_category = note.get("category", "Other")
                category_index = (
                    categories.index(old_category)
                    if old_category in categories
                    else len(categories) - 1
                )

                edited_category = st.selectbox(
                    "Edit category",
                    categories,
                    index=category_index,
                    key=f"category_{note_id}",
                )

                edited_content = st.text_area(
                    "Edit content",
                    value=note.get("content", ""),
                    height=150,
                    key=f"content_{note_id}",
                )

                update_clicked = st.form_submit_button("Update Note")

                if update_clicked:
                    try:
                        updated_note = create_note(
                            edited_title,
                            edited_category,
                            edited_content,
                        )

                        updated_note["id"] = note_id
                        updated_note["created_at"] = note.get(
                            "created_at", updated_note["created_at"]
                        )

                        updated_notes = [
                            updated_note if item.get("id") == note_id else item
                            for item in notes
                        ]

                        save_notes(updated_notes)
                        st.session_state.knowledge_notes = updated_notes

                        st.success("Note updated.")
                        st.rerun()

                    except ValueError as error:
                        st.error(str(error))

            if st.button("Delete This Note", key=f"delete_{note_id}"):
                updated_notes = delete_note(notes, note_id)
                save_notes(updated_notes)
                st.session_state.knowledge_notes = updated_notes
                st.success("Note deleted.")
                st.rerun()
else:
    st.info(
        "No notes found. Write your first note above, "
        "or try a different search."
    )

st.divider()

# Download notes
st.subheader(" Keep a Copy of Your Notes")

if notes:
    st.download_button(
        "Download All Notes as a Text File",
        data=notes_to_text(notes),
        file_name="linguascope_knowledge_notes.txt",
        mime="text/plain",
    )
else:
    st.caption("Save at least one note to enable downloading.")

st.caption(
    "Notes are saved locally in data/knowledge_notes.json. "
    "Keep a backup of your notes using the download button."
)