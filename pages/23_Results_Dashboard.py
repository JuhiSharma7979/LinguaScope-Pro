import json
import os

import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "outputs")

st.set_page_config(page_title="Results Dashboard | LinguaScope", layout="wide")
st.title("Results Dashboard")
st.write("Every number below was measured by `evaluate.py` on held-out test data.")

res_path = os.path.join(OUT, "results.json")
if not os.path.exists(res_path):
    st.warning("No results yet. Run `python evaluate.py` first.")
    st.stop()

R = json.load(open(res_path, encoding="utf-8"))
L = R["lid"]
c = st.columns(4)
c[0].metric("Accuracy", f"{L['accuracy']:.2%}")
c[1].metric("Macro F1", f"{L['macro_f1']:.2%}")
c[2].metric("Languages", L["n_languages"])
c[3].metric("Test sentences", f"{L['n_test']:,}")

tab_dir = os.path.join(OUT, "tables")
st.subheader("Scorecard against the 94% goal")
sc = pd.DataFrame(R["scorecard"])
sc["Value"] = sc["Value"].map(lambda v: f"{v:.2%}")
st.dataframe(sc, use_container_width=True, hide_index=True)

names = {
    "dataset_overview": "Dataset before vs after", "comparison_detectors": "Comparison with other detectors",
    "model_comparison": "Model comparison", "accuracy_by_length": "Accuracy by text length",
    "accuracy_by_domain": "Accuracy by domain", "top_confusions": "Most frequent confusions",
    "codemix_word_level": "Code-switching: words", "codemix_sentence_level": "Code-switching: sentences",
    "hinglish_benchmark": "Hinglish (author-written daily messages)", "translation_threshold": "Translation memory",
    "model_families": "Linear SVM vs FastText vs Transformer (accuracy, speed, size)",
    "regional_languages": "Hindi, Bhojpuri, Magahi, Maithili", "regional_confusion": "Regional language confusions",
    "portuguese_spanish": "Portuguese and Spanish", "hinglish_real_test": "Real Hinglish test (Hinglish-TOP)",
    "hinglish_plain_lid": "What plain language ID says about Hinglish", "dataset_balance": "Class balance",
    "selective_prediction": "Answer only when sure", "codemix_sentence_supervised": "Code-mix detection (supervised)",
    "codemix_word_adapted": "Word tagging (domain-adapted)", "codemix_improvement": "Code-mix detection before/after",
    "translation_phrase_lookup": "Stored-phrase lookup",
}
for key, title in names.items():
    path = os.path.join(tab_dir, key + ".csv")
    if os.path.exists(path):
        st.subheader(title)
        st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)
fig_dir = os.path.join(OUT, "figures")
if os.path.isdir(fig_dir):
    st.subheader("Charts")
    for f in sorted(os.listdir(fig_dir)):
        st.image(os.path.join(fig_dir, f), caption=f[:-4].replace("_", " "))
