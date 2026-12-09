"""Regenerate RESEARCH.md (the measured-results report) from outputs/.   python make_readme.py"""
import json, os
B = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(B, "outputs", "results.json"), encoding="utf-8"))
CMP = json.load(open(os.path.join(B, "outputs", "comparison.json"), encoding="utf-8"))
L, D, C, T = R["lid"], R["dataset"], R["codemix"], R["translation"]
HR = C["hinglish_real"]; S = R["scorecard_summary"]
pct = lambda v: f"{v * 100:.2f}%"
old = open(os.path.join(B, "RESEARCH.md"), encoding="utf-8").read()
i = old.index("| Language converter (new)") if "| Language converter (new)" in old else -1
rows = []
for r in CMP["table"]:
    rows.append(f"| {r['Model']} | {pct(r['Accuracy']) if r['Accuracy'] else 'n/a'} | "
                f"{r['Speed (sent/s)'] or 'n/a'} | {r['Model size (MB)'] or 'n/a'} | {r['Training time']} |")
reg = {r["Language"]: r for r in L["regional"]}
SEL, SUP = R["selective"], C["supervised"]
_a = json.load(open(os.path.join(B, "outputs", "assurance_levels.json"), encoding="utf-8"))
AS = {"standard": _a["standard"], "high": _a["high"], "maximum": _a["very_high"]}
_lt = json.load(open(os.path.join(B, "outputs", "lite_model.json"), encoding="utf-8"))
_ml = json.load(open(os.path.join(B, "outputs", "ml_analysis", "stats.json"), encoding="utf-8"))
AS_ROWS = "\n".join(f"| {k} | {pct(v['test_coverage'])} | {pct(v['test_accuracy_when_answered'])} |" for k, v in AS.items())
BELOW = [r for r in R["scorecard"] if r["Status vs 94%"] == "BELOW 94%"]
text = f"""# LinguaScope Pro

Multilingual language detection, code-switch analysis and language conversion, plus an
everyday assistant app (Streamlit, scikit-learn). Everything runs offline.

## What the project contains

* **Large dataset:** {D['sentences']:,} sentences, {D['labels']} language labels, {D['families']} families,
  {D['scripts']} scripts, capped at 3,000 sentences per language for balance
  (`data/language_dataset.csv`, rebuilt by `python get_data.py`).
* **New regional languages:** Bhojpuri, Maithili and Magahi (3,000 sentences each) next to Hindi.
  F1: Bhojpuri {pct(reg['Bhojpuri']['F1'])}, Maithili {pct(reg['Maithili']['F1'])}, Magahi {pct(reg['Magahi']['F1'])}.
* **Real code-switched test data:** {D['codeswitch']:,} real code-switched sentences (Turkish-German,
  Frisian-Dutch, Telugu-English) and {D['hinglish_real']:,} real human-written Hinglish queries
  (Hinglish-TOP) with their English originals.
* **Answers you can trust:** every result carries a `reliable` flag. Below the confidence threshold
  ({SEL['tau']:.2f}, chosen on validation data) the app says "not sure" and shows its top guesses. Texts it
  does answer are right {pct(SEL['accuracy_when_answered'])} of the time (it answers {pct(SEL['coverage'])} of texts).
* **Supervised code-switch models** trained on real corpora: sentence detector F1 {pct(SUP['f1'])},
  Turkish-German word tagging {pct(SUP['word_sagt'])}.
* **Model comparison:** Linear SVM vs FastText vs a Transformer trained from scratch, on the same data
  (`python compare_models.py`), with speed, size and training time.
* **Language conversion:** offline translation memory ({D['pairs']:,} aligned pairs) with optional
  neural engines (`deep-translator`, `argostranslate`).
* **App pages:** Language Converter, Code-Switch Analyzer and Results Dashboard in addition to the
  original assistant tools.

## Quick start

    python -m pip install -r requirements.txt   # installs scikit-learn 1.8.x (needed to load the saved models)
    streamlit run app.py             # the trained model ships in outputs/model.joblib
    python -m pytest tests

Rebuild everything (internet needed once, about 1.5 hours on one CPU core):

    python download_sources.py       # fetch public corpora into data/raw
    python get_data.py               # build the CSV datasets
    python train.py                  # train the SVM (resumable)
    python compare_models.py         # FastText, Transformer, speed, size
    python evaluate.py               # all metrics, tables, charts, scorecard
    python make_diagrams.py          # architecture / flow diagrams (needs Graphviz)
    python make_paper.py             # LaTeX + PDF + Word research paper (10 tables, numbered equations)
    python make_response.py          # point-by-point response to the review comments

Use from Python:

    from linguascope import detect_language, analyze_text, translate_text
    detect_language("Je voudrais un cafe")["language"]
    analyze_text("Kal meeting 5 baje hai")["code_mixed"]
    translate_text("Ou est la gare ?", target="English")

## Using it (no Streamlit needed)

    python linguascope_cli.py detect "Bonjour tout le monde"
    python linguascope_cli.py detect --assurance high "Hola, como estas?"
    python linguascope_cli.py analyze "Kal meeting 5 baje hai, please time pe aana"
    python linguascope_cli.py translate --target English "Ou est la gare ?"
    python api_server.py --port 8000      # local JSON API: /detect /analyze /translate /health

Assurance levels (chosen on validation data, measured on the test set): the stricter the level, the
more often the system says "not sure" instead of guessing.

| Level | Texts answered | Accuracy of answered texts |
|---|---|---|
{AS_ROWS}

Evaluations that need internet (neural translation measured with BLEU/chrF, the pretrained Transformer)
are completed by `python run_online_evaluation.py`; it could not be run in the build environment, so no
online numbers are reported here.

## For studying and presenting the ML (3rd-year AIML)

* `notebooks/LinguaScope_ML_Walkthrough.ipynb` - the whole ML pipeline explained step by step, using the project's data and model.
* `VIVA_GUIDE.md` - likely questions with answers, generated from the measured results.
* `python ml_analysis.py` - bootstrap confidence intervals, McNemar test, learning curve, hyper-parameter sensitivity,
  top n-grams per language and error analysis (tables in `outputs/tables/ml_*.png`).
  Accuracy {pct(L['accuracy'])} with a 95% interval of {pct(_ml['svm']['accuracy_ci'][0])} to {pct(_ml['svm']['accuracy_ci'][1])}.
* **Lightweight model** (`python make_lite_model.py`): {_lt['lite']['size_mb']:.1f} MB instead of {_lt['full']['size_mb']:.1f} MB, {pct(_lt['lite']['accuracy'])} accuracy,
  {_lt['lite']['sentences_per_sec']:,.0f} sentences per second. Use it with `LINGUASCOPE_LITE=1 python linguascope_cli.py detect "Bonjour"`
  (detection only; it has its own calibrated confidence thresholds).

## Measured results (held-out test data)

| Measure | Value |
|---|---|
| Accuracy ({D['labels']} labels, {L['n_test']:,} test sentences) | {pct(L['accuracy'])} |
| Macro F1 | {pct(L['macro_f1'])} |
| Noisy chat-style text | {pct(L['noisy_accuracy'])} |
| Texts of 10 characters or fewer | {pct(L['by_length'][0]['Accuracy'])} |
| Real Hinglish vs English ({HR['n_test']:,} test messages) | {pct(HR['binary_accuracy'])} |
| Answered texts when the detector is sure (confidence >= {SEL['tau']:.2f}) | {pct(SEL['accuracy_when_answered'])} |
| Turkish-German word tagging, pair known (adapted tagger) | {pct(SUP['word_sagt'])} |
| Frisian-Dutch word tagging, pair known (cross-validated) | {pct(SUP['word_fame_cv'])} |
| Code-mixed sentence detection F1 (supervised) | {pct(SUP['f1'])} |
| Translation memory, exact match on unseen sentences | {pct(T['overall_exact'])} |

### Model families on identical data

| Model | Accuracy | Speed (sent/s) | Size (MB) | Training |
|---|---|---|---|---|
""" + "\n".join(rows) + f"""

**{S['pass']} of {S['measures']} scored measures reach 94%.** Below 94% (exact figures in
`outputs/tables/scorecard.png`):

""" + "\n".join(f"* {r['Measure']}: {r['Value']*100:.2f}%" for r in BELOW) + f"""

## Honest limits

* Test sentences come from the same collections as the training data.
* The offline translator is a lookup of known sentences; neural engines are optional and unmeasured.
* No detector can guarantee a correct answer for every text; use the `reliable` flag.
* A pretrained multilingual Transformer needs a model download; `compare_models.py` runs it when
  the download is possible and otherwise records that it was not measured.
* Hinglish-TOP covers task-oriented queries (alarms, reminders, weather ...).
* Bhojpuri/Magahi/Maithili data are CC BY-NC-SA (non-commercial use); Hindi treebank CC BY-NC-SA.
* Near-identical varieties share one label (see `languages.py`).

## Folders

    data/raw/        public corpora (licences included)     paper/     LaTeX, PDF and Word paper
    data/*.csv       built datasets                         pages/     Streamlit pages
    outputs/         model, results.json, tables, figures   ppt_assets/ slide-ready images

## Data sources and licences

Tatoeba (via LASER), Europarl, UDHR and Genesis (via NLTK), Universal Dependencies treebanks
(SAGT, Fame, TECT, Hindi-HDTB), IIT (BHU) Bhojpuri/Magahi/Maithili resources (CC BY-NC-SA 4.0),
Hinglish-TOP (Apache-2.0). Check the original licences before redistributing.
"""
open(os.path.join(B, "RESEARCH.md"), "w", encoding="utf-8").write(text)
print("RESEARCH.md written")
