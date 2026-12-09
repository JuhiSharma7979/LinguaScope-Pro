
import re
import pandas as pd
import streamlit as st

from utils import get_character_statistics, detect_script

st.set_page_config(
    page_title="Text Statistics",
    page_icon="",
    layout="wide"
)

st.title(" Text Statistics Dashboard")

text = st.text_area(
    "Enter text to analyze",
    placeholder="Paste a paragraph here...",
    height=200
)

if st.button("Analyze Text", type="primary"):
    if not text.strip():
        st.warning("Please enter text first.")
    else:
        stats = get_character_statistics(text)

        col1, col2, col3 = st.columns(3)
        col1.metric("Characters", stats["Characters"])
        col2.metric("Words", stats["Words"])
        col3.metric("Sentences", stats["Sentences"])

        col4, col5, col6 = st.columns(3)
        col4.metric(
            "Characters without spaces",
            stats["Characters without spaces"]
        )
        col5.metric("Unique characters", stats["Unique characters"])
        col6.metric("Writing system", detect_script(text))

        words = [
            re.sub(r"^[^\w]+|[^\w]+$", "", word.lower())
            for word in text.split()
        ]
        words = [word for word in words if word]

        st.subheader("Most frequent words")

        if words:
            frequencies = (
                pd.Series(words)
                .value_counts()
                .head(20)
                .rename_axis("Word")
                .to_frame("Frequency")
            )

            st.bar_chart(frequencies)
            st.dataframe(
                frequencies,
                use_container_width=True
            )

        stats_df = pd.DataFrame([
            {"Statistic": key, "Value": value}
            for key, value in stats.items()
        ])

        st.download_button(
            "Download statistics",
            data=stats_df.to_csv(index=False).encode("utf-8"),
            file_name="text_statistics.csv",
            mime="text/csv"
        )