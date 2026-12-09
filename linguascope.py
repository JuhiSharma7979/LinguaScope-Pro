"""
LinguaScope Pro - public API.

    from linguascope import (detect_language, detect_multiple, analyze_text,
                             translate_text, build_dataset)

Everything runs offline.  Heavy lifting lives in:
    lid_data.py   dataset construction      lid_model.py  language-ID model
    codemix.py    word-level code-switching hinglish.py   romanised Hindi
    translator.py language conversion       evaluate.py   all metrics/tables
The names below match the ones used by the Streamlit pages.
"""

import os
import threading
from functools import lru_cache

import numpy as np

from languages import display_name

BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(BASE, "outputs")
LITE = os.environ.get("LINGUASCOPE_LITE", "") not in ("", "0")   # lightweight 5 MB model (detection only)
MODEL_PATH = os.path.join(OUTPUTS, "model_lite.joblib" if LITE else "model.joblib")
HINGLISH_PATH = os.path.join(OUTPUTS, "hinglish.joblib")
CONFIG_PATH = os.path.join(OUTPUTS, "config.json")
CODEMIX_PATH = os.path.join(OUTPUTS, "codemix_models.joblib")


@lru_cache(maxsize=1)
def load_model():
    from lid_model import LIDModel
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Run:  python lid_data.py  &&  python train.py")
    return LIDModel.load(MODEL_PATH)


@lru_cache(maxsize=1)
def get_hinglish():
    import joblib
    import pandas as pd
    from hinglish import HinglishTagger
    if os.path.exists(HINGLISH_PATH):
        return joblib.load(HINGLISH_PATH)
    data = pd.read_csv(os.path.join(BASE, "data", "language_dataset.csv"))
    pairs, originals = [], []
    real = os.path.join(BASE, "data", "hinglish_real.csv")
    if os.path.exists(real):                     # real human-written Hinglish, TRAIN split only
        hr = pd.read_csv(real)
        tr = hr[hr.split == "train"]
        pairs = list(zip(tr.loc[tr.label == "hinglish", "english_original"],
                         tr.loc[tr.label == "hinglish", "text"]))
        originals = tr.loc[tr.label == "english", "text"].tolist()
    train = data[data.split == "train"]
    latin_other = train[(train.script == "Latin") & (~train.label.isin(["eng", "hin"]))]
    other = latin_other.sample(n=min(4000, len(latin_other)), random_state=1)["text"].tolist()
    tagger = HinglishTagger().fit(
        train.loc[train.label == "hin", "text"].head(3000),
        train.loc[train.label == "eng", "text"].head(2500),
        top_pairs=pairs, english_originals=originals, other_sentences=other)
    os.makedirs(OUTPUTS, exist_ok=True)
    joblib.dump(tagger, HINGLISH_PATH, compress=3)
    return tagger


@lru_cache(maxsize=1)
def get_analyzer():
    """Code-switch analyzer configured exactly as it was when it was measured."""
    import json

    import joblib

    from codemix import CodeMixAnalyzer
    an = CodeMixAnalyzer(load_model(), get_hinglish())
    if os.path.exists(CONFIG_PATH):
        cfg = json.load(open(CONFIG_PATH, encoding="utf-8"))
        an.switch_penalty, an.prior_weight, an.min_prob = cfg["auto_params"]
        an.hinglish_penalty = cfg.get("hinglish_penalty", an.hinglish_penalty)
        an.min_tokens = cfg.get("min_tokens", an.min_tokens)
        an.min_minority = cfg.get("min_minority", an.min_minority)
        an.pair_top_n = cfg.get("pair_top_n", an.pair_top_n)
    if os.path.exists(CODEMIX_PATH):
        an.attach(joblib.load(CODEMIX_PATH))
    return an


class NamedClassifier:
    """scikit-learn-like wrapper that speaks language NAMES (used by pages)."""

    def __init__(self, model):
        self.model = model
        self.classes_ = np.array([display_name(c) for c in model.classes_])

    def predict(self, texts):
        return np.array([display_name(c) for c in self.model.predict(list(texts))])

    def predict_proba(self, texts):
        return self.model.predict_proba(list(texts))


def build_classifier():
    return NamedClassifier(load_model())


@lru_cache(maxsize=1)
def get_config():
    """Settings measured by evaluate.py (confidence threshold, code-switch parameters)."""
    import json
    if os.path.exists(CONFIG_PATH):
        return json.load(open(CONFIG_PATH, encoding="utf-8"))
    return {}


ASSURANCE_PATH = os.path.join(OUTPUTS, "assurance_levels_lite.json" if LITE else "assurance_levels.json")


@lru_cache(maxsize=1)
def assurance_levels():
    """Confidence thresholds measured by validation data: standard, high, maximum."""
    import json
    if os.path.exists(ASSURANCE_PATH):
        raw = json.load(open(ASSURANCE_PATH, encoding="utf-8"))
        return {"standard": raw["standard"], "high": raw["high"], "maximum": raw["very_high"]}
    return {"standard": {"threshold": get_config().get("min_confidence", 0.84)}}


def detect_language(text, assurance="standard"):
    """
    Return {'language', 'code', 'confidence', 'top3', 'reliable', 'min_confidence', 'assurance'}.

    assurance: 'standard' (answered texts about 99.1% right, 95.6% answered), 'high' (99.5%, 92.3%)
    or 'maximum' (99.96%, 18.8% answered). See outputs/assurance_levels.json.

    'reliable' is False when the confidence is below the threshold that was chosen
    on validation data so that answered texts are right about 99% of the time. For such
    texts the caller should show 'not sure' and the top guesses, not one firm answer.
    """
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if not text.strip():
        raise ValueError("Please enter some text.")
    top = load_model().predict_top_k(text, k=3)
    levels = assurance_levels()
    if assurance not in levels:
        raise ValueError(f"assurance must be one of {sorted(levels)}")
    tau = levels[assurance]["threshold"]
    return {"language": display_name(top[0][0]), "code": top[0][0],
            "confidence": top[0][1], "reliable": bool(top[0][1] >= tau), "min_confidence": tau,
            "assurance": assurance,
            "top3": [(display_name(c), p) for c, p in top]}


def detect_multiple(texts):
    valid = [t for t in texts if isinstance(t, str) and t.strip()]
    if not valid:
        return []
    labels = load_model().predict(valid)
    return [{"text": t, "language": display_name(l)} for t, l in zip(valid, labels)]


# The cached CodeMixAnalyzer keeps per-call flags on itself (_last_hinglish, _last_pair),
# so concurrent callers (Streamlit sessions, API threads) must not interleave inside it.
_ANALYZER_LOCK = threading.Lock()


def analyze_text(text, assurance="standard"):
    """Language + word-level code-switching analysis for one message."""
    base = detect_language(text, assurance)
    with _ANALYZER_LOCK:
        mix = get_analyzer().analyze(text)
    base["code_mixed"] = mix
    base["language_model_top1"] = base["language"]
    # Latin-script Hindi / Hinglish is invisible to a model trained on native
    # scripts, so the word-level analysis decides the displayed language.
    if mix["is_code_mixed"] and "Hinglish" in mix["pattern"]:
        base["language"] = "Hinglish (Hindi + English)"
    elif mix["dominant"] == "hin_rom" and not mix["is_code_mixed"]:
        base["language"] = "Hindi (romanised)"
        base["code"] = "hin_rom"
    return base


def translate_text(text, source=None, target="eng", use_engine=True, threshold=None,
                   providers=None):
    """
    Translate text into ``target`` (label like 'fra', ISO code 'fr' or name 'French').

    Uses the provider pipeline in linguascope_core.translation (translation memory,
    LLM, NLLB/Marian, Argos, Google, gloss). ``use_engine=False`` keeps the original
    offline-only behaviour: translation memory (threshold 0.55) and word gloss.
    Returns a dict with text, status, message, confidence, method, source, target,
    note, attempts ... ; ``text`` is None when nothing could be translated.
    """
    from linguascope_core.translation import get_translation_service

    if not use_engine:
        providers = ["memory", "gloss"]
        threshold = 0.55 if threshold is None else threshold
    result = get_translation_service().translate(
        text, source=source or "auto", target=target, providers=providers,
        memory_threshold=threshold)
    return result.legacy()


def build_dataset():
    """The full monolingual dataset as a DataFrame (text, language, ...)."""
    import pandas as pd
    path = os.path.join(BASE, "data", "language_dataset.csv")
    if not os.path.exists(path):
        import lid_data
        lid_data.main()
    return pd.read_csv(path)


def get_training_data():
    df = build_dataset()
    df = df[df.split == "train"]
    return df["text"].tolist(), df["language"].tolist()


if __name__ == "__main__":
    for s in ["Where is the nearest bus stop?", "Je voudrais un cafe, s'il vous plait.",
              "Kal meeting 5 baje hai, please time pe aana",
              "Ich habe heute keine Zeit fur die Besprechung."]:
        r = analyze_text(s)
        print(f"{s!r}\n   -> {r['language']} ({r['confidence']:.1%}); "
              f"mixed={r['code_mixed']['is_code_mixed']}")
