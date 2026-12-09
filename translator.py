"""
Language conversion (translation) for LinguaScope Pro.

Three layers, tried in this order by ``translate()``:

1. OFFLINE TRANSLATION MEMORY (always available, no download)
   Built from the 88,000+ aligned sentence pairs in data/parallel_corpus.csv
   (100+ languages <-> English).  A sentence is translated by finding the most
   similar known sentence (character n-gram TF-IDF cosine similarity) and
   returning its aligned translation.  Any language pair works through English
   as a pivot.  The similarity is returned as a confidence score and the
   system ABSTAINS when it is below the threshold instead of inventing text.

2. WORD GLOSS (offline, low confidence)
   For sentences the memory cannot answer, a word-by-word gloss into English
   is produced from a bilingual lexicon learned from the same parallel data
   (Dice co-occurrence).  It is labelled as a gloss, never as a translation.

3. OPTIONAL ENGINES (used when installed / online)
       pip install deep-translator      -> online neural translation
       pip install argostranslate       -> offline neural translation
   They give full-sentence translation for unseen text.  They are optional
   because they need a download or an internet connection.
"""

import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from languages import display_name, name_to_label
from lid_data import normalise

BASE = os.path.dirname(os.path.abspath(__file__))
PARALLEL = os.path.join(BASE, "data", "parallel_corpus.csv")

DEFAULT_THRESHOLD = 0.55          # minimum cosine similarity to accept a match
ENGLISH = "eng"

# language label -> code used by the optional online/offline engines
ENGINE_CODES = {
    "afr": "af", "amh": "am", "ara": "ar", "aze": "az", "bel": "be", "ben": "bn",
    "bul": "bg", "cat": "ca", "ceb": "ceb", "ces": "cs", "cym": "cy", "dan": "da",
    "deu": "de", "ell": "el", "eng": "en", "epo": "eo", "est": "et", "eus": "eu",
    "fin": "fi", "fra": "fr", "fry": "fy", "gla": "gd", "gle": "ga", "glg": "gl",
    "heb": "iw", "hin": "hi", "hbs": "hr", "hun": "hu", "hye": "hy", "msa": "ms",
    "isl": "is", "ita": "it", "jav": "jw", "jpn": "ja", "kat": "ka", "kaz": "kk",
    "khm": "km", "kor": "ko", "kur": "ku", "lat": "la", "lit": "lt", "lvs": "lv",
    "mal": "ml", "mar": "mr", "mkd": "mk", "mon": "mn", "nld": "nl", "nor": "no",
    "oci": "oc", "pes": "fa", "pol": "pl", "por": "pt", "ron": "ro", "rus": "ru",
    "slk": "sk", "slv": "sl", "spa": "es", "sqi": "sq", "swe": "sv", "swh": "sw",
    "tam": "ta", "tel": "te", "tgl": "tl", "tha": "th", "tur": "tr", "uig": "ug",
    "ukr": "uk", "urd": "ur", "uzb": "uz", "vie": "vi", "xho": "xh", "yid": "yi",
    "zho": "zh-CN",
}


def _tokens(text):
    return re.findall(r"\w+", str(text).lower())


class _Index:
    """TF-IDF nearest-neighbour index over one list of sentences."""

    def __init__(self, sentences, answers):
        self.sentences = list(sentences)
        self.answers = list(answers)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                   sublinear_tf=True, lowercase=True,
                                   dtype=np.float32)
        self.matrix = self.vec.fit_transform(self.sentences)

    def query(self, text, k=1):
        q = self.vec.transform([text])
        sims = (self.matrix @ q.T).toarray().ravel()
        if k == 1:
            i = int(np.argmax(sims))
            return [(i, float(sims[i]))]
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]


class Translator:
    """Offline translation memory with confidence and graceful fallback."""

    def __init__(self, parallel=None, splits=("train", "val", "test"),
                 threshold=DEFAULT_THRESHOLD):
        if parallel is None:
            parallel = pd.read_csv(PARALLEL)
        parallel = parallel[parallel["split"].isin(splits)]
        self.pairs = {lab: g for lab, g in parallel.groupby("label")}
        self.threshold = threshold
        self._src_index, self._eng_index, self._lexicon = {}, {}, {}
        self._global_eng = None

    # ------------------------------------------------------------------
    @property
    def languages(self):
        return sorted(self.pairs) + [ENGLISH]

    def supports(self, label):
        return label == ENGLISH or label in self.pairs

    def _src(self, label):
        if label not in self._src_index:
            g = self.pairs[label]
            self._src_index[label] = _Index(g["src"], g["eng"])
        return self._src_index[label]

    def _eng(self, label):
        if label not in self._eng_index:
            g = self.pairs[label]
            self._eng_index[label] = _Index(g["eng"], g["src"])
        return self._eng_index[label]

    def _english_global(self):
        """Index over every English sentence, remembering which pairs hold it."""
        if self._global_eng is None:
            frame = pd.concat(self.pairs.values(), ignore_index=True)
            self._global_eng = (_Index(frame["eng"], frame["src"]), frame)
        return self._global_eng

    # ------------------------------------------------------------------
    def to_english(self, text, source):
        if source == ENGLISH:
            return text, 1.0
        if source not in self.pairs:
            return None, 0.0
        idx = self._src(source)
        i, sim = idx.query(text)[0]
        return idx.answers[i], sim

    def from_english(self, text, target):
        if target == ENGLISH:
            return text, 1.0
        if target not in self.pairs:
            return None, 0.0
        idx = self._eng(target)
        i, sim = idx.query(text)[0]
        return idx.answers[i], sim

    # ------------------------------------------------------------------
    def translate_memory(self, text, source, target):
        """Return dict(text, confidence, method) or text=None when unsure."""
        if source == target:
            return {"text": text, "confidence": 1.0, "method": "identity"}

        if target == ENGLISH:
            out, sim = self.to_english(text, source)
            method = "translation memory"
        elif source == ENGLISH:
            out, sim = self.from_english(text, target)
            method = "translation memory"
        else:                                   # pivot through English
            mid, s1 = self.to_english(text, source)
            if mid is None:
                return {"text": None, "confidence": 0.0, "method": "unsupported"}
            out, s2 = self.from_english(mid, target)
            sim = s1 * s2
            method = "translation memory (via English)"

        if out is None:
            return {"text": None, "confidence": 0.0, "method": "unsupported"}
        if sim < self.threshold:
            return {"text": None, "confidence": sim, "method": "below threshold"}
        return {"text": out, "confidence": sim, "method": method}

    # ------------------------------------------------------------------
    def _build_lexicon(self, label, min_count=2, min_dice=0.25):
        """Word -> English word using Dice co-occurrence on the parallel data."""
        g = self.pairs[label]
        src_count, eng_count, joint = Counter(), Counter(), defaultdict(Counter)
        for s, e in zip(g["src"], g["eng"]):
            st, et = set(_tokens(s)), set(_tokens(e))
            src_count.update(st)
            eng_count.update(et)
            for a in st:
                for b in et:
                    joint[a][b] += 1
        lex = {}
        for a, row in joint.items():
            if src_count[a] < min_count:
                continue
            best, score = None, 0.0
            for b, c in row.items():
                d = 2.0 * c / (src_count[a] + eng_count[b])
                if d > score:
                    best, score = b, d
            if best and score >= min_dice:
                lex[a] = (best, score)
        return lex

    def gloss(self, text, source):
        """Word-by-word English gloss (offline fallback, low confidence)."""
        if source not in self.pairs:
            return None
        if source not in self._lexicon:
            self._lexicon[source] = self._build_lexicon(source)
        lex = self._lexicon[source]
        out, hit = [], 0
        for tok in _tokens(text):
            if tok in lex:
                out.append(lex[tok][0])
                hit += 1
            else:
                out.append(f"[{tok}]")
        if not out:
            return None
        return {"text": " ".join(out), "confidence": hit / len(out),
                "method": "word gloss (not a translation)"}

    # ------------------------------------------------------------------
    @staticmethod
    def engine_available():
        try:
            import deep_translator  # noqa: F401
            return "deep-translator (online)"
        except Exception:
            pass
        try:
            import argostranslate  # noqa: F401
            return "argostranslate (offline)"
        except Exception:
            return None

    def translate_engine(self, text, source, target):
        """Optional full-sentence engines.  Returns None if none is usable."""
        s = ENGINE_CODES.get(source)
        t = ENGINE_CODES.get(target)
        if not s or not t:
            return None
        try:
            from deep_translator import GoogleTranslator
            out = GoogleTranslator(source=s, target=t).translate(text)
            if out:
                return {"text": out, "confidence": None,
                        "method": "deep-translator (online engine)"}
        except Exception:
            pass
        try:
            import argostranslate.translate as at
            out = at.translate(text, s.split("-")[0], t.split("-")[0])
            if out:
                return {"text": out, "confidence": None,
                        "method": "argostranslate (offline engine)"}
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    def translate(self, text, source, target, use_engine=True):
        """
        Translate ``text`` from ``source`` to ``target`` (labels such as
        'fra', 'hin', 'eng').  Returns a dict with keys
        text, confidence, method, source, target, note.
        """
        base = {"source": source, "target": target, "note": ""}
        res = self.translate_memory(text, source, target)
        if res["text"] is not None:
            base.update(res)
            return base
        if use_engine:
            eng = self.translate_engine(text, source, target)
            if eng:
                base.update(eng)
                return base
        if target == ENGLISH:
            g = self.gloss(text, source)
            if g:
                base.update(g)
                base["note"] = ("No close sentence in the offline memory. "
                                "Showing a word-by-word gloss only.")
                return base
        base.update({"text": None, "confidence": res.get("confidence", 0.0),
                     "method": res["method"],
                     "note": ("No reliable offline translation. Install "
                              "'deep-translator' (online) or 'argostranslate' "
                              "for unseen sentences.")})
        return base


_default = None


def get_translator():
    global _default
    if _default is None:
        _default = Translator()
    return _default


def translate(text, source, target, **kw):
    return get_translator().translate(text, source, target, **kw)


def language_choices():
    """[(label, display_name)] for the UI drop-downs."""
    t = get_translator()
    return [(lab, display_name(lab)) for lab in t.languages]


def label_from_name(name):
    return name_to_label(name)
