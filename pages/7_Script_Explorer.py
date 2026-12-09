
import re
import unicodedata
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Script Explorer",
    page_icon="",
    layout="wide"
)

st.title(" Writing-System Explorer")

RANGES = [
    ("Latin", 0x0041, 0x024F),
    ("Greek", 0x0370, 0x03FF),
    ("Cyrillic", 0x0400, 0x052F),
    ("Arabic", 0x0600, 0x06FF),
    ("Devanagari", 0x0900, 0x097F),
    ("Bengali", 0x0980, 0x09FF),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Thai", 0x0E00, 0x0E7F),
    ("Hiragana", 0x3040, 0x309F),
    ("Katakana", 0x30A0, 0x30FF),
    ("Han", 0x4E00, 0x9FFF),
    ("Hangul", 0xAC00, 0xD7AF),
]


def script_of(char):
    for name, start, end in RANGES:
        if start <= ord(char) <= end:
            return name
    return "Other"


text = st.text_area(
    "Enter text in one or more writing systems",
    value="Hello नमस्ते مرحبا こんにちは",
    height=150
)

if st.button("Analyze scripts", type="primary"):
    if not text.strip():
        st.warning("Please enter text.")
    else:
        rows = []

        for char in text:
            if char.isspace():
                continue

            rows.append({
                "Character": char,
                "Unicode": f"U+{ord(char):04X}",
                "Unicode name": unicodedata.name(char, "UNKNOWN"),
                "Script": script_of(char),
            })

        df = pd.DataFrame(rows)

        counts = (
            df[df["Script"] != "Other"]["Script"]
            .value_counts()
        )

        col1, col2 = st.columns(2)
        col1.metric("Characters inspected", len(df))
        col2.metric("Scripts found", len(counts))

        if not counts.empty:
            st.subheader("Script distribution")
            st.bar_chart(counts)

        st.subheader("Character details")
        st.dataframe(df, hide_index=True, use_container_width=True)

        st.download_button(
            "Download results",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="script_analysis.csv",
            mime="text/csv"
        )

st.caption(
    "Script ranges help identify writing systems, not the language. "
    "Several languages may use the same writing system."
)