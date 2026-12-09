"""
Hinglish support: romanised Hindi (Hindi written in Latin letters) versus
English, at word level.

Training data (all offline, built from the project's own corpora)
    * Hindi sentences (Devanagari) from the dataset are transliterated to Latin
      letters and 'casualised' the way people type on phones
      ("aaj", "nahi", "kya", "hai") -> romanised-Hindi word types.
    * English word types come from the English sentences of the dataset.
    * A hand-checked list of very common Hinglish function words is added.
      (The GLUECoS tweet word list was tested but excluded: it contains many
      non-Hindi words and made the lexicon unreliable.)

IMPORTANT: no large public corpus of romanised Hinglish sentences can be
downloaded without crawling social media, so Hinglish results in the report
are measured on a small author-curated benchmark and are clearly labelled as
such.  They are NOT presented as a public benchmark result.
"""

import os
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

BASE = os.path.dirname(os.path.abspath(__file__))
VOCAB = os.path.join(BASE, "data", "raw", "codeswitch", "hinglish_roman_vocab.txt")

_DEV = re.compile(r"[\u0900-\u097F]")
_WORD = re.compile(r"[\w']+", re.UNICODE)

# very common Hinglish function words typed by real users (hand-checked)
CORE_HINGLISH = {
    "hai", "hain", "hoga", "hogi", "tha", "thi", "nahi", "nahin",
    "nhi", "kya", "kyun", "kyu", "kaise", "kaisa", "kab", "kahan", "kaun", "kitna",
    "main", "mai", "mein", "mujhe", "mera", "meri", "mere", "tum", "tumhe",
    "tumhara", "aap", "aapko", "aapka", "hum", "humein", "hamara", "yeh", "ye",
    "woh", "wo", "isko", "usko", "ko", "ka", "ki", "ke", "se", "par", "pe", "me",
    "aur", "ya", "lekin", "magar", "agar", "toh", "to", "bhi", "hi", "na",
    "abhi", "kal", "aaj", "parso", "ab", "phir", "fir", "baad", "pehle",
    "jaldi", "der", "bahut", "bohot", "zyada", "kam", "thoda", "sab", "kuch",
    "koi", "kuchh", "karo", "kar", "karna", "kiya", "karte", "karenge", "kare",
    "aana", "aao", "aa", "jao", "ja", "jana", "gaya", "gayi", "gaye", "chalo",
    "chal", "rahe", "raha", "rahi", "milte", "milna", "dena", "do", "de", "lena",
    "le", "lo", "bolo", "bol", "bata", "batao", "dekho", "dekh", "suno", "sun",
    "samajh", "pata", "theek", "thik", "accha", "acha", "achha", "sahi", "galat",
    "yaar", "bhai", "dost", "ghar", "paisa", "paise", "kaam", "log", "din",
    "raat", "subah", "shaam", "khana", "chai", "pani", "bas", "bilkul", "zaroor",
    "shukriya", "dhanyavad", "namaste", "sirf", "wala", "wali", "wale", "sath",
    "saath", "liye", "lie", "wahan", "yahan", "idhar", "udhar", "kyunki", "isliye",
    "mat", "chahiye", "sakta", "sakte", "sakti", "padega", "padta", "lagta",
    "lagta", "mil", "gaya", "hua", "hui", "hue", "wapas", "bahar", "andar",
}


# words that are valid in BOTH English and Hinglish: scored neutral so the
# neighbouring words decide ("to", "do", "me", "main", "par" ...)
AMBIGUOUS = {
    "to", "me", "do", "the", "main", "par", "hi", "ho", "a", "aa", "ja", "le",
    "de", "ya", "bas", "kar", "pe", "na", "so", "use", "mat", "sab", "is", "in",
    "an", "as", "no", "ok", "he", "we", "us", "am", "on", "or", "if", "lo",
    "mil", "ki", "ke", "ka", "ko", "se", "be", "by", "my", "hum", "din", "ab",
}


def _load_vocab():
    if not os.path.exists(VOCAB):
        return []
    with open(VOCAB, encoding="utf-8") as f:
        return [w.strip().lower() for w in f if w.strip().isalpha()]


def casualise(roman):
    """ITRANS-like transliteration -> how people type Hinglish on a phone."""
    w = roman.lower()
    w = w.replace("aa", "a").replace("ee", "i").replace("oo", "u")
    w = w.replace("sh", "sh").replace("chh", "chh")
    w = re.sub(r"[^a-z']", "", w)
    # Hindi drops the final schwa: "bazara" -> "bazar" (keep short words)
    if len(w) > 3 and w.endswith("a") and w[-2] not in "aeiou":
        w = w[:-1]
    return w


def devanagari_to_roman(text):
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    itrans = transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)
    # ITRANS capitals mark long vowels; lowercase them to the casual spelling
    return " ".join(casualise(w) for w in _WORD.findall(itrans) if w)


class HinglishTagger:
    """
    Context-aware word tagger: romanised Hindi ('hin_rom') versus everything else.

    A word is described by its characters (1-4 grams), its suffix/prefix, the
    word itself and the words before and after it.  A logistic-regression model
    is trained on

      * real Hinglish-TOP training pairs: a word of the human-written Hinglish
        query that does not occur in its English original is romanised Hindi,
        a word that does is English (weak but real word-level supervision),
      * the English originals (all English),
      * Hindi sentences transliterated to Latin letters (all romanised Hindi),
      * English and other Latin-script sentences (French, Spanish, German ...)
        as 'not Hindi' examples, so that other languages are not mistaken for
        Hinglish.
    """

    N_FEATURES = 2 ** 19

    def __init__(self):
        self.clf = None
        self.hasher = None
        self.hindi_words = set(CORE_HINGLISH)      # kept for the lexicon helpers
        self.english_words = set()

    @staticmethod
    def _features(words):
        low = [w.lower() for w in words]
        out = []
        for i, w in enumerate(low):
            p = low[i - 1] if i else "<s>"
            n = low[i + 1] if i + 1 < len(low) else "</s>"
            f = ["w=" + w, "p=" + p, "n=" + n, "pw=" + p + "_" + w, "wn=" + w + "_" + n,
                 "s2=" + w[-2:], "s3=" + w[-3:], "p2=" + w[:2], "len=%d" % min(len(w), 9)]
            b = "^" + w + "$"
            for k in (1, 2, 3, 4):
                f += ["c=" + b[j:j + k] for j in range(len(b) - k + 1)]
            out.append(f)
        return out

    @staticmethod
    def _words(text):
        return [w for w in _WORD.findall(str(text)) if w.isalpha() and len(w) >= 2]

    def _add(self, X, y, sentences, label):
        for s in sentences:
            ws = self._words(s)
            if ws:
                X.extend(self._features(ws))
                y.extend([label] * len(ws))

    def fit(self, hindi_sentences, english_sentences, top_pairs=None,
            english_originals=(), other_sentences=()):
        from sklearn.feature_extraction import FeatureHasher
        from sklearn.linear_model import LogisticRegression

        X, y = [], []
        for en_q, cs_q in (top_pairs or []):
            en_tokens = set(w.lower() for w in _WORD.findall(en_q))
            ws = self._words(cs_q)
            if not ws:
                continue
            X.extend(self._features(ws))
            y.extend([0 if w.lower() in en_tokens else 1 for w in ws])
        self._add(X, y, english_originals, 0)
        self._add(X, y, english_sentences, 0)
        self._add(X, y, other_sentences, 0)
        romanised = [devanagari_to_roman(s) for s in hindi_sentences if _DEV.search(s)]
        self._add(X, y, romanised, 1)
        self.hasher = FeatureHasher(n_features=self.N_FEATURES, input_type="string",
                                   alternate_sign=False)
        self.clf = LogisticRegression(C=3.0, max_iter=300, solver="liblinear")
        self.clf.fit(self.hasher.transform(X), np.array(y))
        return self

    def scores(self, words):
        """Evidence per word: > 0 romanised Hindi, < 0 not Hindi (logit, clipped)."""
        keep = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 2]
        out = [0.0] * len(words)
        if keep:
            sub = [words[i] for i in keep]
            sc = self.clf.decision_function(self.hasher.transform(self._features(sub)))
            for i, v in zip(keep, np.clip(sc, -6.0, 6.0)):
                out[i] = float(v)
        return out
