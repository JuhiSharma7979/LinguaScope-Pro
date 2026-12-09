
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Language Family Explorer",
    page_icon="",
    layout="wide"
)

st.title(" Language Family Explorer")

data = [
    ("English", "Indo-European", "Germanic"),
    ("German", "Indo-European", "Germanic"),
    ("French", "Indo-European", "Romance"),
    ("Spanish", "Indo-European", "Romance"),
    ("Hindi", "Indo-European", "Indo-Aryan"),
    ("Bengali", "Indo-European", "Indo-Aryan"),
    ("Russian", "Indo-European", "Slavic"),
    ("Arabic", "Afro-Asiatic", "Semitic"),
    ("Hebrew", "Afro-Asiatic", "Semitic"),
    ("Mandarin Chinese", "Sino-Tibetan", "Sinitic"),
    ("Japanese", "Japonic", "Japanese"),
    ("Korean", "Koreanic", "Koreanic"),
    ("Tamil", "Dravidian", "South Dravidian"),
    ("Telugu", "Dravidian", "South-Central Dravidian"),
    ("Thai", "Kra-Dai", "Tai"),
    ("Turkish", "Turkic", "Turkic"),
    ("Finnish", "Uralic", "Finnic"),
    ("Swahili", "Niger-Congo", "Bantu"),
]

df = pd.DataFrame(
    data,
    columns=["Language", "Family", "Branch"]
)

family_options = ["All families"] + sorted(df["Family"].unique())
selected = st.selectbox("Choose a language family", family_options)

filtered = (
    df if selected == "All families"
    else df[df["Family"] == selected]
)

col1, col2 = st.columns(2)
col1.metric("Languages displayed", len(filtered))
col2.metric("Families displayed", filtered["Family"].nunique())

st.dataframe(
    filtered,
    hide_index=True,
    use_container_width=True
)

st.subheader("Languages per family")
st.bar_chart(
    df["Family"].value_counts().rename_axis("Family")
)

st.caption(
    "This small reference list is educational and is not a complete "
    "classification of the world's languages."
)