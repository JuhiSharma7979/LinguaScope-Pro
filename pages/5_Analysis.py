
import os
import json
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

st.set_page_config(
    page_title="Model Analysis",
    page_icon="",
    layout="wide"
)

st.title(" Language Model Analysis")

metrics_path = os.path.join(OUTPUT_DIR, "metrics.json")
matrix_path = os.path.join(OUTPUT_DIR, "confusion_matrix.csv")
image_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")

if not os.path.exists(metrics_path):
    st.warning("No evaluation results found. Train the model first.")
    st.code("python linguascope.py", language="powershell")
    st.stop()

with open(metrics_path, "r", encoding="utf-8") as file:
    metrics = json.load(file)

col1, col2, col3 = st.columns(3)

col1.metric("Evaluation accuracy", f"{metrics['accuracy']:.2%}")
col2.metric("Training examples", metrics["training_samples"])
col3.metric("Testing examples", metrics["testing_samples"])

st.subheader("Supported languages")
st.write(", ".join(metrics["languages"]))

report = metrics.get("classification_report", {})
rows = []

for language in metrics["languages"]:
    values = report.get(language, {})
    rows.append({
        "Language": language,
        "Precision": values.get("precision", 0),
        "Recall": values.get("recall", 0),
        "F1 score": values.get("f1-score", 0),
        "Support": values.get("support", 0),
    })

st.subheader("Classification report")
st.dataframe(
    pd.DataFrame(rows).round(3),
    hide_index=True,
    use_container_width=True
)

if os.path.exists(matrix_path):
    st.subheader("Confusion matrix")
    matrix = pd.read_csv(matrix_path, index_col=0)
    st.dataframe(matrix, use_container_width=True)

if os.path.exists(image_path):
    st.image(image_path, caption="Confusion matrix visualization")

st.caption(
    "Evaluation results depend on the size and quality of the training data. "
    "The starter dataset is intended for demonstration, not benchmarking."
)