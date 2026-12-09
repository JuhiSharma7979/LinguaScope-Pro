import pandas as pd
import streamlit as st

from codemix import label_name
from linguascope import analyze_text

st.set_page_config(page_title="Code-Switch Analyzer | LinguaScope", layout="wide")
st.title("Code-Switch Analyzer")
st.write(
    "Messages that mix languages (for example Hinglish: Hindi + English) are common "
    "in daily life. This tool tags the language of every word and tells you whether "
    "the message is code-mixed."
)

examples = {
    "Hinglish": "Kal meeting 5 baje hai, please time pe aana",
    "Turkish-German": "Em ben hep DVD baktim ondan sonra Vokabel habe ich gelernt",
    "French-English": "Je vais au meeting demain mais je suis tres tired",
    "Spanish-English": "Voy a la store para comprar some bread",
}
pick = st.selectbox("Try an example", ["(type your own)"] + list(examples))
text = st.text_area("Message", value=examples.get(pick, ""), height=110)

if text.strip():
    res = analyze_text(text)
    mix = res["code_mixed"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Main language", res["language"])
    c2.metric("Confidence", f"{res['confidence']:.0%}")
    c3.metric("Code-mixed?", "Yes" if mix["is_code_mixed"] else "No")
    c4.metric("Language switches", mix["switches"])
    st.markdown(f"**Pattern:** {mix['pattern']}")

    palette = ["#cfe8ff", "#ffe0b5", "#d9f2d0", "#f6d1e8", "#e3dcff"]
    labels = [l for l, _ in mix["languages"]]
    color = {n: palette[i % len(palette)] for i, n in enumerate(labels)}
    html = []
    for tok, lab in mix["tokens"]:
        if lab:
            nm = label_name(lab)
            html.append(f"<span style='background:{color.get(nm, '#eee')};padding:3px 6px;"
                        f"border-radius:6px;margin:2px;display:inline-block' title='{nm}'>{tok}</span>")
        else:
            html.append(f"<span style='margin:2px'>{tok}</span>")
    st.markdown(" ".join(html), unsafe_allow_html=True)
    st.caption("Hover a word to see its language.")
    st.table(pd.DataFrame([(n, f"{s:.0%}") for n, s in mix["languages"]],
                          columns=["Language", "Share of words"]))
