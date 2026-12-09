
import streamlit as st

from study_tools import (
    extract_vocabulary,
    make_flashcards,
    make_quiz,
)

st.set_page_config(
    page_title="Study Companion | LinguaScope",
    page_icon="",
    layout="wide",
)

st.title(" Study Companion")
st.write(
    "Turn your class notes into revision cards, quick quizzes, "
    "and vocabulary lists."
)

st.markdown(
    """
    **How to use:** Paste your notes below, then choose a study activity.
    For better flashcards, you can also write notes in this format:

    `Term: Definition`
    """
)

notes = st.text_area(
    "Paste your study notes here",
    height=220,
    placeholder=(
        "Example:\n"
        "Machine Learning: A branch of AI that learns patterns from data.\n"
        "Natural Language Processing: A field that helps computers process human language.\n"
        "A neural network contains interconnected artificial neurons."
    ),
    key="study_notes",
)

tab1, tab2, tab3 = st.tabs(
    ["️ Flashcards", " Practice Quiz", " Vocabulary"]
)

with tab1:
    st.subheader("Create your revision cards")

    if st.button("Create Flashcards", key="create_flashcards"):
        if not notes.strip():
            st.warning("Please paste your notes first.")
        else:
            st.session_state.study_cards = make_flashcards(notes)
            st.session_state.study_card_index = 0

    cards = st.session_state.get("study_cards", [])

    if cards:
        index = st.session_state.get("study_card_index", 0)
        index = min(index, len(cards) - 1)
        card = cards[index]

        st.progress((index + 1) / len(cards))
        st.caption(f"Card {index + 1} of {len(cards)}")

        st.markdown("###  Question")
        st.info(card["question"])

        if st.button("Show Answer", key=f"show_card_{index}"):
            st.session_state[f"show_card_answer_{index}"] = True

        if st.session_state.get(f"show_card_answer_{index}", False):
            st.markdown("###  Answer")
            st.success(card["answer"])

        previous_col, next_col = st.columns(2)

        with previous_col:
            if st.button("⬅️ Previous", disabled=index == 0):
                st.session_state.study_card_index = index - 1
                st.rerun()

        with next_col:
            if st.button("Next ️", disabled=index >= len(cards) - 1):
                st.session_state.study_card_index = index + 1
                st.rerun()

        st.download_button(
            "Download Flashcards",
            data="\n\n".join(
                f"Question: {c['question']}\nAnswer: {c['answer']}"
                for c in cards
            ),
            file_name="linguascope_flashcards.txt",
            mime="text/plain",
        )

with tab2:
    st.subheader("Test what you remember")
    number_of_questions = st.slider(
        "Number of questions",
        min_value=1,
        max_value=10,
        value=5,
        key="quiz_question_count",
    )

    if st.button("Generate Practice Quiz", key="generate_quiz"):
        if not notes.strip():
            st.warning("Please paste your notes first.")
        else:
            st.session_state.study_quiz = make_quiz(
                notes, number_of_questions
            )
            st.session_state.study_quiz_submitted = False

    quiz = st.session_state.get("study_quiz", [])

    if quiz:
        if not st.session_state.get("study_quiz_submitted", False):
            with st.form("study_quiz_form"):
                answers = []

                for i, question in enumerate(quiz):
                    st.markdown(f"**Question {i + 1}.**")
                    st.write(question["question"])
                    answer = st.text_input(
                        "Your answer",
                        key=f"study_quiz_answer_{i}",
                    )
                    answers.append(answer)

                submitted = st.form_submit_button("Check My Answers")

            if submitted:
                score = 0
                results = []

                for question, answer in zip(quiz, answers):
                    correct = (
                        answer.strip().casefold()
                        == question["answer"].strip().casefold()
                    )
                    score += int(correct)
                    results.append({
                        "question": question["question"],
                        "your_answer": answer.strip() or "(No answer)",
                        "correct_answer": question["answer"],
                        "correct": correct,
                    })

                st.session_state.study_quiz_results = results
                st.session_state.study_quiz_score = score
                st.session_state.study_quiz_submitted = True
                st.rerun()

        if st.session_state.get("study_quiz_submitted", False):
            score = st.session_state.study_quiz_score
            total = len(quiz)

            st.metric("Your Score", f"{score} / {total}")

            if score == total:
                st.success("Excellent! You answered every question correctly.")
            else:
                st.info("Review the answers below and try again.")

            for i, result in enumerate(
                st.session_state.study_quiz_results, start=1
            ):
                st.markdown(f"**Question {i}:** {result['question']}")
                if result["correct"]:
                    st.success(
                        f"Correct! Your answer: {result['your_answer']}"
                    )
                else:
                    st.error(
                        f"Your answer: {result['your_answer']}"
                    )
                    st.write(
                        f"Correct answer: {result['correct_answer']}"
                    )

            if st.button("Try Quiz Again"):
                st.session_state.study_quiz_submitted = False
                st.rerun()

        st.caption(
            "This is a simple fill-in-the-blank quiz generated from your notes. "
            "It checks answers by exact word matching."
        )

with tab3:
    st.subheader("Important words from your notes")
    vocabulary_limit = st.slider(
        "Maximum words to show",
        min_value=5,
        max_value=30,
        value=15,
        key="vocabulary_limit",
    )

    if st.button("Extract Vocabulary", key="extract_vocabulary"):
        if not notes.strip():
            st.warning("Please paste your notes first.")
        else:
            st.session_state.study_vocabulary = extract_vocabulary(
                notes, vocabulary_limit
            )

    vocabulary = st.session_state.get("study_vocabulary", [])

    if vocabulary:
        st.write("These are frequently occurring meaningful words in your notes.")
        st.dataframe(
            [
                {"Word": word, "Frequency": count}
                for word, count in vocabulary
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Vocabulary",
            data="\n".join(
                f"{word}: {count} occurrence(s)"
                for word, count in vocabulary
            ),
            file_name="linguascope_vocabulary.txt",
            mime="text/plain",
        )

st.divider()
st.caption(
    "LinguaScope Study Companion | A simple tool for personal revision "
    "and vocabulary practice."
)