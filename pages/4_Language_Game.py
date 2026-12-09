
import random
import streamlit as st

st.set_page_config(
    page_title="Language Game",
    page_icon="",
    layout="wide"
)

st.title(" Guess the Language")
st.write("Read the sentence and choose the language.")

QUESTIONS = [
    {
        "text": "Bonjour, comment allez-vous ?",
        "answer": "French",
        "options": ["French", "German", "Spanish", "Italian"],
    },
    {
        "text": "नमस्ते, आप कैसे हैं?",
        "answer": "Hindi",
        "options": ["Hindi", "English", "French", "Dutch"],
    },
    {
        "text": "Hola, ¿cómo estás?",
        "answer": "Spanish",
        "options": ["German", "Spanish", "Italian", "Portuguese"],
    },
    {
        "text": "Guten Morgen!",
        "answer": "German",
        "options": ["French", "Dutch", "German", "English"],
    },
    {
        "text": "Olá, como você está?",
        "answer": "Portuguese",
        "options": ["Spanish", "Portuguese", "Italian", "French"],
    },
]

if "game_questions" not in st.session_state:
    st.session_state.game_questions = random.sample(
        QUESTIONS, len(QUESTIONS)
    )
    st.session_state.game_answers = {}
    st.session_state.game_submitted = False

questions = st.session_state.game_questions

if not st.session_state.game_submitted:
    with st.form("language_quiz"):
        for index, item in enumerate(questions):
            st.markdown(f"### Question {index + 1}")
            st.write(item["text"])

            st.radio(
                "Choose the language",
                item["options"],
                key=f"game_answer_{index}",
                index=None,
            )

        submitted = st.form_submit_button("Submit quiz")

    if submitted:
        st.session_state.game_answers = {
            index: st.session_state.get(f"game_answer_{index}")
            for index in range(len(questions))
        }
        st.session_state.game_submitted = True
        st.rerun()

else:
    score = 0

    for index, item in enumerate(questions):
        answer = st.session_state.game_answers.get(index)

        if answer == item["answer"]:
            score += 1
            st.success(f"Question {index + 1}: Correct!")
        else:
            st.error(
                f"Question {index + 1}: Correct answer: {item['answer']}"
            )

    st.metric("Your score", f"{score}/{len(questions)}")

    if score == len(questions):
        st.balloons()
        st.success("Excellent! You answered every question correctly.")

    if st.button("Play again"):
        for index in range(len(questions)):
            st.session_state.pop(f"game_answer_{index}", None)

        st.session_state.game_questions = random.sample(
            QUESTIONS, len(QUESTIONS)
        )
        st.session_state.game_answers = {}
        st.session_state.game_submitted = False
        st.rerun()