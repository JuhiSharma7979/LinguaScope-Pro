from html import escape

import streamlit as st

from linguascope_core.errors import LinguaScopeError
from linguascope_core.sentiment import get_sentiment_service
from ui import page_header, setup_page, show_error

setup_page("Sentiment")
page_header("Sentiment",
            "Find out whether a text is positive, negative, neutral or mixed, and which words decided it. "
            "Handles negation, sarcasm, 'but' clauses, slang, emoji and Hinglish.")

EXAMPLES = [
    "The movie was good at first, but terrible now.",
    "Yeah great, another Monday meeting. Just what I needed.",
    "khana bahut accha tha yaar, paisa vasool 🔥",
    "service accha nahi tha",
    "I love the camera but the battery is awful.",
    "Not bad at all!",
    "The package arrived on Tuesday.",
]
COLORS = {"Positive": "green", "Negative": "red", "Neutral": "gray", "Mixed": "orange"}

single, batch = st.tabs(["One text", "Many texts"])

with single:
    picked = st.pills("Try an example", EXAMPLES, key="se_example")
    if picked and st.session_state.get("se_loaded") != picked:
        st.session_state["se_text"] = picked
        st.session_state["se_loaded"] = picked
    text = st.text_area("Text", key="se_text", height=120, placeholder="Type a review, a message, a tweet...")
    if st.button("Analyze sentiment", type="primary", key="se_go"):
        st.session_state.pop("se_result", None)
        try:
            st.session_state["se_result"] = get_sentiment_service().analyze(text).model_dump()
            st.session_state["se_input"] = text
        except (LinguaScopeError, TypeError, ValueError) as exc:
            show_error(exc)

    r = st.session_state.get("se_result")
    if r and st.session_state.get("se_input") == text:
        with st.container(border=True):
            a, b = st.columns([2, 3], gap="large")
            with a:
                st.markdown(f'<div class="ls-answer ls-sent-{r["label"].lower()}">{r["label"]}</div>',
                            unsafe_allow_html=True)
                st.progress(r["confidence"], text=f"Confidence {r['confidence']:.0%}")
                st.caption(f"Score {r['score']:+.2f} on a -1 to +1 scale. Language: {r['language']}. {r['method']}.")
            with b:
                st.markdown("**What decided it**")
                if r["signals"]:
                    top = max(abs(s["weight"]) for s in r["signals"]) or 1
                    rows = []
                    for s in r["signals"][:8]:
                        width = max(4, int(abs(s["weight"]) / top * 100))
                        cls = "pos" if s["weight"] >= 0 else "neg"
                        effect = f"<small>{escape(s['effect'])}</small>" if s["effect"] else ""
                        rows.append(f'<div class="ls-sig"><span>{escape(s["phrase"])} '
                                    f'({s["weight"]:+.1f})</span><div class="ls-bar {cls}" '
                                    f'style="width:{width}%"></div>{effect}</div>')
                    st.markdown("".join(rows), unsafe_allow_html=True)
                else:
                    st.caption("No sentiment words found.")
                for note in r["notes"]:
                    st.caption(note)
    elif r:
        st.caption("The text changed. Press Analyze sentiment to update the result.")

with batch:
    lines = st.text_area("One text per line", height=200, key="se_batch",
                         placeholder="Great service!\nThe app keeps crashing\nkhana thanda tha")
    if st.button("Analyze all", key="se_batch_go"):
        svc = get_sentiment_service()
        rows = []
        for line in [x for x in lines.splitlines() if x.strip()]:
            res = svc.analyze(line)
            rows.append({"Text": line, "Sentiment": res.label, "Confidence": round(res.confidence, 2),
                         "Score": res.score, "Key phrase": res.signals[0].phrase if res.signals else ""})
        if rows:
            st.dataframe(rows, hide_index=True, use_container_width=True)
            counts = {k: sum(1 for x in rows if x["Sentiment"] == k) for k in COLORS}
            st.bar_chart({"Texts": counts})
        else:
            st.caption("Add at least one line.")

st.divider()
st.caption("Offline engine: a compositional lexicon model (curated English/Hinglish/Hindi lists on top of the "
           "VADER lexicon). Measured accuracy on 50 unseen everyday sentences: 70%; it can miss sentiment that "
           "is only implied. Set SENTIMENT_BACKEND=hf (multilingual transformer) or =llm in .env for harder text.")
