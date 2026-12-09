
import streamlit as st

from ui import output_box

from text_tools import (
    clean_text,
    extract_keywords,
    get_text_metrics,
    summarize_text,
)


st.set_page_config(
    page_title="Smart Text Toolkit | LinguaScope",
    page_icon="",
    layout="wide",
)

st.title(" Smart Text Toolkit")
st.write(
    "Your everyday assistant for summarizing study notes, "
    "finding important keywords, and cleaning copied text."
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 14px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.2);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Tip: Paste an article, lecture notes, research text, "
    "or an email draft below to get started."
)

user_text = st.text_area(
    "Enter or paste your text",
    placeholder=(
        "Paste your study notes, article, assignment text, "
        "or other content here..."
    ),
    height=220,
    key="smart_text_input",
)

if user_text.strip():
    metrics = get_text_metrics(user_text)

    st.subheader(" Text overview")

    metric_columns = st.columns(4)

    metric_columns[0].metric("Words", metrics["words"])
    metric_columns[1].metric("Characters", metrics["characters"])
    metric_columns[2].metric("Sentences", metrics["sentences"])
    metric_columns[3].metric("Paragraphs", metrics["paragraphs"])

st.divider()

summary_tab, keywords_tab, cleaner_tab = st.tabs(
    [
        " Summarizer",
        " Keyword Extractor",
        " Text Cleaner",
    ]
)


# ------------------------------------------------------------
# TAB 1: SUMMARIZER
# ------------------------------------------------------------

with summary_tab:
    st.subheader(" Smart Text Summarizer")
    st.write(
        "Create a shorter version of your text by selecting "
        "important sentences from the original."
    )

    summary_length = st.slider(
        "Number of sentences in the summary",
        min_value=1,
        max_value=10,
        value=3,
    )

    if st.button(
        "Generate Summary",
        type="primary",
        key="generate_summary",
    ):
        st.session_state.pop("smart_summary", None)
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            summary = summarize_text(
                user_text,
                sentence_count=summary_length,
            )

            st.session_state["smart_summary"] = summary

    if st.session_state.get("smart_summary"):
        summary = st.session_state["smart_summary"]

        st.success("Summary generated!")
        output_box("Your summary", summary, key_prefix="summary_output", height=180,
                   filename="linguascope_summary.txt")


# ------------------------------------------------------------
# TAB 2: KEYWORD EXTRACTOR
# ------------------------------------------------------------

with keywords_tab:
    st.subheader(" Important Keyword Extractor")
    st.write(
        "Identify frequently occurring meaningful words. "
        "This can help with revision, document tags, and topic outlines."
    )

    keyword_count = st.slider(
        "Number of keywords",
        min_value=3,
        max_value=20,
        value=10,
        key="keyword_count",
    )

    if st.button(
        "Extract Keywords",
        type="primary",
        key="extract_keywords",
    ):
        st.session_state.pop("smart_keywords", None)
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            keywords = extract_keywords(
                user_text,
                top_n=keyword_count,
            )
            st.session_state["smart_keywords"] = keywords

    if st.session_state.get("smart_keywords") is not None:
        keywords = st.session_state["smart_keywords"]

        if keywords:
            st.success(f"Found {len(keywords)} keywords.")

            for index, (word, frequency) in enumerate(keywords, start=1):
                st.write(f"**{index}. {word}** — appears {frequency} time(s)")

            keyword_text = "\n".join(
                f"{word}: {frequency}"
                for word, frequency in keywords
            )

            st.download_button(
                "⬇️ Download Keywords",
                data=keyword_text,
                file_name="linguascope_keywords.txt",
                mime="text/plain",
                key="download_keywords",
            )
        else:
            st.info(
                "No meaningful keywords were found. Try entering "
                "a longer passage."
            )


# ------------------------------------------------------------
# TAB 3: TEXT CLEANER
# ------------------------------------------------------------

with cleaner_tab:
    st.subheader(" Text Cleaner")
    st.write(
        "Normalize extra spaces and excessive line breaks in "
        "copied notes, articles, and documents."
    )

    if st.button(
        "Clean Text",
        type="primary",
        key="clean_text_button",
    ):
        st.session_state.pop("smart_cleaned_text", None)
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            cleaned = clean_text(user_text)
            st.session_state["smart_cleaned_text"] = cleaned

    if st.session_state.get("smart_cleaned_text"):
        cleaned = st.session_state["smart_cleaned_text"]

        st.success("Text cleaned!")

        output_box("Cleaned text", cleaned, key_prefix="cleaned_output", height=220,
                   filename="linguascope_cleaned_text.txt")

st.divider()

st.caption(
    "LinguaScope Smart Text Toolkit | Extractive summarization, "
    "frequency-based keywords, and basic text cleaning."
)