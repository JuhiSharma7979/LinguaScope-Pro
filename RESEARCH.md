# LinguaScope Pro

Multilingual language detection, code-switch analysis and language conversion, plus an
everyday assistant app (Streamlit, scikit-learn). Everything runs offline.

## What the project contains

* **Large dataset:** 125,391 sentences, 106 language labels, 28 families,
  21 scripts, capped at 3,000 sentences per language for balance
  (`data/language_dataset.csv`, rebuilt by `python get_data.py`).
* **New regional languages:** Bhojpuri, Maithili and Magahi (3,000 sentences each) next to Hindi.
  F1: Bhojpuri 96.51%, Maithili 98.32%, Magahi 96.49%.
* **Real code-switched test data:** 2,680 real code-switched sentences (Turkish-German,
  Frisian-Dutch, Telugu-English) and 10,896 real human-written Hinglish queries
  (Hinglish-TOP) with their English originals.
* **Answers you can trust:** every result carries a `reliable` flag. Below the confidence threshold
  (0.84, chosen on validation data) the app says "not sure" and shows its top guesses. Texts it
  does answer are right 99.13% of the time (it answers 95.50% of texts).
* **Supervised code-switch models** trained on real corpora: sentence detector F1 81.66%,
  Turkish-German word tagging 98.79%.
* **Model comparison:** Linear SVM vs FastText vs a Transformer trained from scratch, on the same data
  (`python compare_models.py`), with speed, size and training time.
* **Language conversion:** offline translation memory (88,792 aligned pairs) with optional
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
| standard | 95.64% | 99.10% |
| high | 92.27% | 99.49% |
| maximum | 18.81% | 99.96% |

Evaluations that need internet (neural translation measured with BLEU/chrF, the pretrained Transformer)
are completed by `python run_online_evaluation.py`; it could not be run in the build environment, so no
online numbers are reported here.

## For studying and presenting the ML (3rd-year AIML)

* `notebooks/LinguaScope_ML_Walkthrough.ipynb` - the whole ML pipeline explained step by step, using the project's data and model.
* `VIVA_GUIDE.md` - likely questions with answers, generated from the measured results.
* `python ml_analysis.py` - bootstrap confidence intervals, McNemar test, learning curve, hyper-parameter sensitivity,
  top n-grams per language and error analysis (tables in `outputs/tables/ml_*.png`).
  Accuracy 97.60% with a 95% interval of 97.32% to 97.88%.
* **Lightweight model** (`python make_lite_model.py`): 5.2 MB instead of 34.8 MB, 97.38% accuracy,
  8,274 sentences per second. Use it with `LINGUASCOPE_LITE=1 python linguascope_cli.py detect "Bonjour"`
  (detection only; it has its own calibrated confidence thresholds).

## Measured results (held-out test data)

| Measure | Value |
|---|---|
| Accuracy (106 labels, 12,545 test sentences) | 97.60% |
| Macro F1 | 96.77% |
| Noisy chat-style text | 97.27% |
| Texts of 10 characters or fewer | 93.24% |
| Real Hinglish vs English (3,000 test messages) | 99.17% |
| Answered texts when the detector is sure (confidence >= 0.84) | 99.13% |
| Turkish-German word tagging, pair known (adapted tagger) | 98.79% |
| Frisian-Dutch word tagging, pair known (cross-validated) | 92.77% |
| Code-mixed sentence detection F1 (supervised) | 81.66% |
| Translation memory, exact match on unseen sentences | 0.12% |

### Model families on identical data

| Model | Accuracy | Speed (sent/s) | Size (MB) | Training |
|---|---|---|---|---|
| Linear SVM (LinguaScope Pro) | 97.60% | 5,487 | 34.8 | 5.8 min |
| FastText | 95.97% | 22,984 | 326.9 | 1.0 min |
| FastText (quantised) | 95.84% | 11,111 | 8.5 | 1.0 min |
| Transformer encoder (from scratch, char-level) | 83.79% | 1,393 | 2.0 | 31.0 min |
| Pretrained XLM-RoBERTa language detector | n/a | n/a | n/a | not measured: huggingface.co is not reachable from this machine |

**29 of 38 scored measures reach 94%.** Below 94% (exact figures in
`outputs/tables/scorecard.png`):

* Accuracy, 1-10 chars: 93.24%
* Word tagging, Frisian-Dutch (cross-validated): 92.77%
* Code-mixed sentence detection F1: 81.66%
* Code-mixed sentence detection accuracy: 79.22%
* Word tagging, Frisian-Dutch (speech), language pair NOT given: 86.25%
* Hinglish queries flagged as code-mixed: 91.93%
* Accuracy, 80 daily messages: 85.00%
* Unseen sentences: exact-match precision (sim >= 0.80): 0.81%
* Unseen sentences: exact match overall (no threshold): 0.12%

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
