
import streamlit as st

st.set_page_config(
    page_title="NLP Study Notes",
    page_icon="",
    layout="wide"
)

st.title(" NLP and Linguistics Study Notes")
st.write("Use these notes to prepare for your college project presentation.")

TOPICS = {
    "Language identification": (
        "Predicting which language a text belongs to.",
        "The app predicts a language for an input sentence."
    ),
    "Character n-grams": (
        "Short sequences of characters, such as 'hel' and 'ell' in 'hello'.",
        "Different languages often have different character patterns."
    ),
    "TF-IDF": (
        "A method for representing text features as numerical values.",
        "The vectorizer converts character patterns into model features."
    ),
    "Logistic regression": (
        "A supervised machine-learning classification algorithm.",
        "The classifier uses learned weights to score candidate languages."
    ),
    "Model evaluation": (
        "Measuring predictions against labelled test examples.",
        "Accuracy measures the fraction of test predictions that are correct."
    ),
    "Confusion matrix": (
        "A table comparing true labels with predicted labels.",
        "It helps reveal which language labels the model confuses."
    ),
    "Script detection": (
        "Identifying the writing system using character properties.",
        "Hindi commonly uses Devanagari, while English commonly uses Latin."
    ),
    "Cosine similarity": (
        "A measure of the angle between numerical vectors.",
        "It can compare text feature profiles but does not compare meaning directly."
    ),
    "Model limitations": (
        "Predictions may be unreliable on short or unsupported text.",
        "Similar languages and small training datasets can cause mistakes."
    ),
}

search = st.text_input("Search study topics")

for topic, (meaning, example) in TOPICS.items():
    if (
        search.lower() in topic.lower()
        or search.lower() in meaning.lower()
    ):
        with st.expander(topic):
            st.write("**Meaning:**", meaning)
            st.write("**Example:**", example)

st.divider()
st.subheader("Practice quiz")

questions = [
    {
        "question": "What is the main purpose of LinguaScope?",
        "options": [
            "Language identification",
            "Video editing",
            "Image generation",
        ],
        "answer": "Language identification",
    },
    {
        "question": "What does TF-IDF create?",
        "options": [
            "A numerical text representation",
            "A video file",
            "A database server",
        ],
        "answer": "A numerical text representation",
    },
    {
        "question": "Does script detection always identify a language?",
        "options": [
            "Yes",
            "No, multiple languages can share a script",
        ],
        "answer": "No, multiple languages can share a script",
    },
]

for i, item in enumerate(questions):
    choice = st.radio(
        item["question"],
        item["options"],
        key=f"study_quiz_{i}",
    )

    if st.button("Check answer", key=f"study_check_{i}"):
        if choice == item["answer"]:
            st.success("Correct!")
        else:
            st.error(f"Correct answer: {item['answer']}")