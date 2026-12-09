
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Phrasebook",
    page_icon="",
    layout="wide"
)

st.title(" Multilingual Phrasebook")
st.write("Explore common expressions in the starter dataset's languages.")

PHRASES = {
    "Greeting": {
        "English": "Hello",
        "French": "Bonjour",
        "Spanish": "Hola",
        "German": "Hallo",
        "Italian": "Ciao",
        "Portuguese": "Olá",
        "Dutch": "Hallo",
        "Hindi": "नमस्ते",
    },
    "Good morning": {
        "English": "Good morning",
        "French": "Bonjour",
        "Spanish": "Buenos días",
        "German": "Guten Morgen",
        "Italian": "Buongiorno",
        "Portuguese": "Bom dia",
        "Dutch": "Goedemorgen",
        "Hindi": "सुप्रभात",
    },
    "Thank you": {
        "English": "Thank you",
        "French": "Merci",
        "Spanish": "Gracias",
        "German": "Danke",
        "Italian": "Grazie",
        "Portuguese": "Obrigado / Obrigada",
        "Dutch": "Dank je",
        "Hindi": "धन्यवाद",
    },
    "How are you?": {
        "English": "How are you?",
        "French": "Comment allez-vous ?",
        "Spanish": "¿Cómo estás?",
        "German": "Wie geht es dir?",
        "Italian": "Come stai?",
        "Portuguese": "Como você está?",
        "Dutch": "Hoe gaat het?",
        "Hindi": "आप कैसे हैं?",
    },
    "Goodbye": {
        "English": "Goodbye",
        "French": "Au revoir",
        "Spanish": "Adiós",
        "German": "Auf Wiedersehen",
        "Italian": "Arrivederci",
        "Portuguese": "Adeus",
        "Dutch": "Tot ziens",
        "Hindi": "अलविदा",
    },
}

phrase = st.selectbox("Choose a phrase", list(PHRASES.keys()))
language = st.selectbox(
    "Filter by language",
    ["All languages"] + list(PHRASES[phrase].keys())
)

rows = []

for lang, translation in PHRASES[phrase].items():
    if language == "All languages" or language == lang:
        rows.append({
            "Language": lang,
            "Phrase": phrase,
            "Translation": translation,
        })

df = pd.DataFrame(rows)

st.dataframe(df, hide_index=True, use_container_width=True)

st.download_button(
    "Download phrasebook CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="linguascope_phrasebook.csv",
    mime="text/csv"
)

st.caption("Translations are examples for learning and should be verified for formal use.")