"""
Sentiment analysis that copes with real, messy input.

Default engine: a compositional lexicon model (in the spirit of VADER, extended
for Indian code-mixed text). It is fully offline, explainable and fast:

  tokens      words (incl. Devanagari with vowel signs), emoji, emoticons, "10/10"
  phrases     "waste of money", "can't recommend it enough", "paisa vasool" ... (longest match)
  negation    English pre-negation ("not good", "never again", "didn't like")
              and Hinglish/Hindi POST-negation ("accha nahi tha", "अच्छा नहीं है")
  intensity   boosters ("very", "bahut", "ekdum"), dampeners ("kinda", "thoda"),
              CAPS, elongation ("sooo goood"), exclamation marks
  clauses     "but/however/lekin" -> the clause after counts x1.5, before x0.5;
              "although/though" clauses count x0.5; questions and "if" clauses are damped
  time        "good at first, terrible now" -> the latest state wins (no false "Mixed")
              "I used to love it" -> implies it is no longer loved
  sarcasm     "yeah great, another Monday meeting", "just what I needed", "love how it
              crashes every time", 🙄 ... -> positive words are flipped, confidence lowered
  mixed       strong praise AND strong criticism of different things -> "Mixed"

Output: label (Positive / Neutral / Negative / Mixed), confidence, compound score,
the phrases that drove the decision and plain-English notes.

Optional: SENTIMENT_BACKEND=hf (or ensemble) adds a multilingual transformer
(cardiffnlp/twitter-xlm-roberta-base-sentiment) when transformers is installed.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from typing import Optional

from . import sentiment_lexicon as L
from .config import Settings, get_settings
from .errors import InputError
from .logs import get_logger
from .schemas import SentimentResult, SentimentSignal

log = get_logger("sentiment")

_TOKEN = re.compile(
    r"(?:>:\(|:'\(|[:;=][\-']?[)(\]\[dDpP/|])|<3|"
    r"[\U0001F300-\U0001FAFF☀-➿]️?|"
    r"\d+/\d+|"
    r"[\wऀ-෿̀-ͯ‌‍]+(?:['’][\wऀ-෿]+)*(?:-[\wऀ-෿]+)*|"
    r"[.,;:!?।]+"
)
_SENT_END = {".", "!", "?", "।", "...", "!!", "?!", "!?"}
_INTERROGATIVES = {"is", "are", "was", "were", "do", "does", "did", "can", "could", "will", "would",
                   "should", "have", "has", "kya", "how", "what", "why", "which", "who", "क्या", "kaisa",
                   "kaise", "kaisi"}
_LIKE_SUBJECTS = {"i", "we", "you", "they", "really", "totally", "definitely", "do", "does", "did",
                  "would", "i'd", "also", "just", "actually", "she", "he", "people", "kids", "everyone"}
_NEGATION_BREAKERS = {"believe", "wait", "stop", "help", "imagine", "resist", "deny", "express", "describe"}
_FINE_NOUN_PREV = {"a", "the", "late", "traffic", "paid", "pay", "heavy", "parking"}

_SARCASM_PATTERNS = [
    (re.compile(r"\byeah,?\s+right\b"), "'yeah right'"),
    (re.compile(r"\b(?:just|exactly)\s+what\s+i\s+(?:needed|wanted)\b"), "'just what I needed'"),
    (re.compile(r"\b(?:oh|yeah|wow),?\s+(?:great|wonderful|perfect|fantastic|joy|brilliant|lovely|nice|cool|sure|awesome)\b"),
     "sarcastic interjection"),
    (re.compile(r"\bthanks?\s+for\s+nothing\b"), "'thanks for nothing'"),
    (re.compile(r"\b(?:love|loving|like)\s+(?:it\s+)?(?:how|when)\b.{0,80}?\b(?:never|always|not|\w+n't|crash\w*|"
                r"break\w*|broke|fail\w*|late|wait\w*|stuck|again|freez\w*|lag\w*|hang\w*)\b"), "'love how it ...' + a complaint"),
    (re.compile(r"\bas\s+if\b"), "'as if'"),
    (re.compile(r"\bsure,?\s+because\b"), "'sure, because'"),
    (re.compile(r"(?:^|\s)/s\b"), "'/s' marker"),
    (re.compile(r"🙄"), "eye-roll emoji"),
    (re.compile(r"\bjust\s+(?:perfect|great|wonderful|brilliant|fantastic|lovely|awesome)\b\s*[.!]*\s*$"),
     "'just perfect' after a mishap"),
    (re.compile(r"\bslow\s+clap\b"), "'slow clap'"),
    (re.compile(r"\b(?:great|good|nice)\s+(?:job|work|going)\b.{0,60}?\b(?:again|broke\w*|crash\w*|fail\w*|late|lost|ruin\w*)\b|"
                r"\b(?:again|broke\w*|crash\w*|fail\w*|late|lost|ruin\w*)\b.{0,60}?\b(?:great|good|nice)\s+(?:job|work|going)\b"),
     "praise next to a failure"),
    (re.compile(r"\b(?:waah|wah)\b.{0,30}\b(?:kya\s+baat|bahut\s+badhiya)\b.{0,60}\b(?:phir|fir|again|bekar|kharab)\b"),
     "Hinglish sarcastic praise"),
]
_INTERJECTION_START = re.compile(r"^\s*(?:oh\s+)?(?:great|perfect|wonderful|fantastic|brilliant|lovely|nice|awesome|"
                                 r"cool|wow|fabulous|amazing|terrific)\s*[,.!]+\s*\S")


@dataclass
class _Tok:
    text: str        # lower-cased
    raw: str
    clause: int = 0
    sentence: int = 0
    valence: float = 0.0
    consumed: bool = False
    phrase: Optional[str] = None
    effects: list = field(default_factory=list)


@dataclass
class _Clause:
    idx: int
    sentence: int
    start_word: Optional[str] = None
    tokens: list = field(default_factory=list)
    weight: float = 1.0
    earlier: bool = False
    later: bool = False
    question: bool = False
    conditional: bool = False
    used_to: bool = False


_SUFFIXES = (("iest", "y"), ("ier", "y"), ("ily", "y"), ("est", ""), ("er", ""), ("ly", ""),
             ("est", "e"), ("er", "e"), ("ly", "le"))


def _lookup(word: str) -> Optional[float]:
    for table in (L.ENGLISH, L.HINGLISH, L.HINDI, L.EUROPEAN, L.EMOJI, L.VADER):
        if word in table:
            return table[word]
    return None


def _lex(word: str) -> Optional[float]:
    """Valence of a word: curated tables, then VADER, then simple English suffix stripping."""
    v = _lookup(word)
    if v is not None or len(word) < 5 or not word.isascii() or not word.isalpha():
        return v
    for suf, rep in _SUFFIXES:
        if word.endswith(suf):
            base = word[: -len(suf)] + rep
            if len(base) >= 3:
                v = _lookup(base)
                if v is not None:
                    return round(v * 0.9, 3)
    return None


def _collapse(word: str) -> tuple[str, bool]:
    """'soooo' -> 'so', 'gooood' -> 'good'. Returns (word, was_elongated)."""
    if not re.search(r"(.)\1\1", word):
        return word, False
    two = re.sub(r"(.)\1{2,}", r"\1\1", word)
    if _lex(two) is not None or two in L.BOOSTERS:
        return two, True
    one = re.sub(r"(.)\1+", r"\1", word)
    return (one, True) if (_lex(one) is not None or one in L.BOOSTERS) else (two, True)


class RuleSentimentEngine:
    NEG_SCALAR = -0.74
    ALPHA = 15.0
    NEUTRAL_BAND = 0.2

    def analyze(self, text: str) -> SentimentResult:
        raw_tokens = _TOKEN.findall(text)
        if not raw_tokens:
            return SentimentResult(label="Neutral", confidence=0.6, score=0.0,
                                   notes=["No words found."], language="Unknown")
        all_caps_msg = sum(1 for t in raw_tokens if t.isalpha() and t.isupper()) > 0.6 * max(
            1, sum(1 for t in raw_tokens if t.isalpha()))
        toks: list[_Tok] = []
        elongated = set()
        for raw in raw_tokens:
            low = raw.lower().replace("’", "'")
            if low.isalpha() and _lex(low) is None and low not in L.BOOSTERS:
                low2, el = _collapse(low)
                if el and low2 != low:
                    elongated.add(len(toks))
                    low = low2
            toks.append(_Tok(low, raw))

        notes: list[str] = []
        languages: set[str] = set()
        self._match_phrases(toks)
        clauses = self._clauses(toks)
        self._score_tokens(toks, elongated, all_caps_msg, languages)
        self._weight_clauses(clauses, notes)
        sarcasm = self._sarcasm(text, toks, notes)

        signals, pos_raw, neg_raw, S = [], 0.0, 0.0, 0.0
        pos_w = neg_w = 0.0
        for t in toks:
            if not t.valence:
                continue
            v = t.valence
            if v > 0:
                pos_raw += v
            else:
                neg_raw += -v
            c = clauses[t.clause]
            w = c.weight
            effects = list(t.effects)
            if w != 1.0:
                effects.append(f"clause weight x{w:g}")
            final = v * w
            if sarcasm and v > 0 and t.sentence in sarcasm:
                final = -0.8 * final
                effects.append("flipped: sarcasm")
            S += final
            if final > 0:
                pos_w += final
            else:
                neg_w += -final
            signals.append(SentimentSignal(phrase=t.phrase or t.raw, weight=round(final, 3),
                                           effect="; ".join(effects)))
        bangs = min(text.count("!"), 4)
        if S and bangs:
            S += math.copysign(0.292 * bangs, S)
        compound = S / math.sqrt(S * S + self.ALPHA) if S else 0.0
        temporal = any("temporal" in n for n in notes)

        # ---- label ---------------------------------------------------------
        major, minor = max(pos_raw, neg_raw), min(pos_raw, neg_raw)
        if (not temporal and not sarcasm and pos_raw >= 1.5 and neg_raw >= 1.5 and minor / major >= 0.5):
            label = "Mixed"
            conf = 0.4 + 0.2 * (minor / major)
            notes.append("Both clear praise and clear criticism: reported as Mixed.")
        elif (abs(compound) < self.NEUTRAL_BAND and not sarcasm and pos_raw >= 1.0 and neg_raw >= 1.0):
            label = "Mixed"
            conf = 0.4 + 0.15 * (minor / major)
            notes.append("Positive and negative points cancel out: reported as Mixed, not Neutral.")
        elif compound >= self.NEUTRAL_BAND:
            label = "Positive"
        elif compound <= -self.NEUTRAL_BAND:
            label = "Negative"
        else:
            label = "Neutral"

        # Confidence mapping fitted on 146 labelled sentences (data/sentiment_*.csv + tests):
        # strong polar scores are right ~97-100% of the time, Mixed and "nothing found" far less.
        if label in ("Positive", "Negative"):
            conf = 0.6 + 0.37 * min(1.0, abs(compound) / 0.6)
            wmaj, wmin = max(pos_w, neg_w), min(pos_w, neg_w)
            if wmaj > 0:
                conf *= 1 - 0.35 * (wmin / wmaj)
            if sarcasm:
                conf *= 0.82
            if len(signals) == 1 and abs(S) < 1.2:
                conf *= 0.92
        elif label == "Neutral":
            words = sum(1 for t in toks if re.match(r"\w", t.text))
            if not signals:
                conf = 0.68 if words >= 4 else 0.55
                notes.append("No sentiment-bearing words found; implied sentiment (e.g. 'my parcel got "
                             "soaked') can be missed. The transformer or LLM backend handles such text better.")
            else:
                conf = 0.7 - 1.4 * abs(compound)
        conf = max(0.35, min(0.97, conf))

        signals.sort(key=lambda s: -abs(s.weight))
        language = ("Hinglish" if "hinglish" in languages else "Hindi" if "hindi" in languages
                    else "English" if "english" in languages or not languages else
                    "Spanish/French/German/Portuguese/Italian")
        if "hinglish" in languages:
            notes.append("Hinglish words scored with the code-mixed lexicon.")
        return SentimentResult(
            label=label, confidence=round(conf, 3), score=round(max(-1.0, min(1.0, compound)), 3),
            positive=round(pos_w, 3), negative=round(neg_w, 3), signals=signals[:10],
            notes=list(dict.fromkeys(notes)), language=language,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _match_phrases(toks: list[_Tok]) -> None:
        n = len(toks)
        i = 0
        while i < n:
            matched = False
            for size in (5, 4, 3, 2, 1):
                if i + size > n:
                    continue
                key = " ".join(t.text for t in toks[i:i + size])
                if key in L.PHRASES and (size > 1 or key not in L.ENGLISH):
                    head = toks[i]
                    head.phrase = " ".join(t.raw for t in toks[i:i + size])
                    head.valence = L.PHRASES[key]
                    head.effects.append("phrase")
                    for t in toks[i + 1:i + size]:
                        t.consumed = True
                    head.consumed = False
                    head.text = "\x00" + key        # marks a matched phrase head
                    i += size
                    matched = True
                    break
            if not matched:
                i += 1

    def _clauses(self, toks: list[_Tok]) -> list[_Clause]:
        clauses = [_Clause(0, 0)]
        sentence = 0
        for i, t in enumerate(toks):
            word = t.text.lstrip("\x00")
            boundary_word = word in L.ADVERSATIVE or word in L.CONCESSIVE or word in ("if", "agar", "unless")
            if boundary_word and clauses[-1].tokens:
                clauses.append(_Clause(len(clauses), sentence, start_word=word))
            elif boundary_word:
                clauses[-1].start_word = word
            t.clause, t.sentence = clauses[-1].idx, sentence
            clauses[-1].tokens.append(i)
            if word in _SENT_END or (word and all(ch in ".!?।" for ch in word)):
                if "?" in word:
                    first = next((toks[j].text for j in clauses[-1].tokens if re.match(r"\w", toks[j].text)), "")
                    sent_clauses = [c for c in clauses if c.sentence == sentence]
                    first = next((toks[j].text for c in sent_clauses for j in c.tokens
                                  if re.match(r"\w", toks[j].text)), first)
                    if first in _INTERROGATIVES:
                        for c in sent_clauses:
                            c.question = True
                sentence += 1
                clauses.append(_Clause(len(clauses), sentence))
            elif word in (",", ";", ":"):
                clauses.append(_Clause(len(clauses), sentence))
        # temporal markers
        for c in clauses:
            words = [toks[j].text.lstrip("\x00") for j in c.tokens]
            joined = " " + " ".join(words) + " "
            c.earlier = any(f" {m} " in joined for m in L.EARLIER) or bool(
                re.search(r" when (?:i|we) (?:first )?(?:bought|got|started|joined|ordered|moved|began) ", joined))
            c.later = any(f" {m} " in joined for m in L.LATER)
            c.used_to = " used to " in joined
            c.conditional = c.start_word in ("if", "agar", "unless")
        return [c for c in clauses] or [_Clause(0, 0)]

    def _score_tokens(self, toks, elongated, all_caps_msg, languages) -> None:
        for i, t in enumerate(toks):
            if t.consumed:
                continue
            word = t.text
            is_phrase = word.startswith("\x00")
            if is_phrase:
                v = t.valence
                key = word[1:]
                languages.add("hinglish" if any(w in L.HINGLISH or w in ("vasool", "aa", "gaya", "nahi")
                                                for w in key.split()) else "english")
            else:
                v = _lex(word)
                if v is None:
                    if re.match(r"[a-z]", word):
                        languages.add("english")
                    continue
                if word in L.HINGLISH:
                    languages.add("hinglish")
                elif word in L.HINDI:
                    languages.add("hindi")
                elif word in L.EUROPEAN and word not in L.ENGLISH:
                    languages.add("european")
                elif word in L.ENGLISH:
                    languages.add("english")
                # context-sensitive words
                prev = self._prev_content(toks, i)
                nxt = toks[i + 1].text if i + 1 < len(toks) else ""
                if word in ("like", "likes", "liked") and prev not in _LIKE_SUBJECTS and word == "like":
                    continue
                if word in ("kind", "sort") and nxt == "of":
                    continue
                if word == "fine" and prev in _FINE_NOUN_PREV:
                    continue
                if word in ("super", "pretty") and nxt and _lex(nxt) is not None:
                    continue           # acts as a booster for the next word
                if word in ("well",):
                    continue
            # boosters / dampeners (look back up to 3 tokens in the same clause)
            scalar = 0.0
            for back, decay in ((1, 1.0), (2, 0.95), (3, 0.9)):
                j = i - back
                if j < 0 or toks[j].clause != t.clause:
                    break
                w = toks[j].text
                if w in L.BOOSTERS:
                    scalar += L.BOOSTERS[w] * decay
                    t.effects.append(f"intensified by '{toks[j].raw}'")
                elif w in L.DIMINISHERS and L.DIMINISHERS[w]:
                    scalar -= L.DIMINISHERS[w] * decay
                    t.effects.append(f"softened by '{toks[j].raw}'")
                elif w == "of" and j - 1 >= 0 and toks[j - 1].text in ("kind", "sort"):
                    scalar -= 0.293
                    t.effects.append("softened by 'kind of'")
                elif w in ("bit", "little") and j - 1 >= 0 and toks[j - 1].text == "a":
                    scalar -= 0.25
            if scalar:
                v += math.copysign(scalar, v)
            if i in elongated:
                v += math.copysign(0.293, v)
                t.effects.append("elongated")
            if t.raw.isupper() and len(t.raw) > 1 and t.raw.isalpha() and not all_caps_msg:
                v += math.copysign(0.733, v)
                t.effects.append("CAPS")
            # negation: English before (3 tokens, same clause), Hinglish/Hindi after
            neg_word = None
            if not (is_phrase and word[1:].split()[0] in L.NEGATORS):
                for back in (1, 2, 3):
                    j = i - back
                    if j < 0 or toks[j].clause != t.clause:
                        break
                    w = toks[j].text
                    if w in L.NEGATORS or w.endswith("n't"):
                        after = toks[j + 1].text if j + 1 < len(toks) else ""
                        if after in _NEGATION_BREAKERS:
                            break      # "can't believe how good", "can't stop smiling"
                        neg_word = toks[j].raw
                        break
            if neg_word is None and any(toks[k].text in ("neither", "nor") and toks[k].clause == t.clause
                                        for k in range(max(0, i - 8), i)):
                neg_word = "neither/nor"
            if neg_word is None:
                j, steps = i + 1, 0
                while j < len(toks) and steps < 3:
                    w = toks[j].text
                    if w in L.POST_NEGATORS:
                        neg_word = toks[j].raw
                        break
                    if w in L.COPULAS or w in L.BOOSTERS:
                        j += 1
                        steps += 1
                        continue
                    break
            if neg_word:
                v *= self.NEG_SCALAR
                t.effects.append(f"negated by '{neg_word}'")
            t.valence = v

    @staticmethod
    def _prev_content(toks, i):
        j = i - 1
        while j >= 0 and (toks[j].text in L.NEGATORS or toks[j].text.endswith("n't")
                          or toks[j].text in L.BOOSTERS):
            j -= 1
        return toks[j].text if j >= 0 else ""

    @staticmethod
    def _weight_clauses(clauses: list[_Clause], notes: list[str]) -> None:
        temporal = any(c.earlier for c in clauses) and any(
            c.later for c in clauses if c.idx > min(x.idx for x in clauses if x.earlier))
        for c in clauses:
            if c.start_word in L.ADVERSATIVE:
                c.weight *= 1.5
                for p in clauses:
                    if p.idx < c.idx and (p.sentence == c.sentence or p.sentence == c.sentence - 1):
                        p.weight *= 0.5
                notes.append(f"Contrast '{c.start_word}': the part after it counts more.")
            elif c.start_word in L.CONCESSIVE:
                c.weight *= 0.5
                notes.append(f"Concession '{c.start_word}': that part counts less.")
            if c.question:
                c.weight *= 0.4
                notes.append("Question: sentiment damped.")
            if c.conditional:
                c.weight *= 0.3
                notes.append("Conditional ('if'): sentiment damped.")
        if temporal:
            for c in clauses:
                if c.earlier:
                    c.weight *= 0.3
                if c.later:
                    c.weight *= 1.6
            notes.append("temporal contrast: the current state counts more than the earlier one.")
        else:
            for c in clauses:
                if c.used_to:
                    c.weight *= -0.6
                    notes.append("'used to' suggests the feeling has changed.")

    @staticmethod
    def _sarcasm(text: str, toks: list[_Tok], notes: list[str]) -> set[int]:
        low = text.lower()
        hits = [name for pat, name in _SARCASM_PATTERNS if pat.search(low)]
        has_neg_situation = any(re.search(rf"\b{re.escape(w)}\b", low) for w in L.NEG_SITUATIONS)
        if _INTERJECTION_START.search(low) and has_neg_situation:
            hits.append("positive interjection about an annoying situation")
        if not hits:
            return set()
        positive = [t for t in toks if t.valence > 0]
        if not positive:
            return set()
        strong_negative = sum(-t.valence for t in toks if t.valence < 0)
        interjection_only = all(h in ("sarcastic interjection",
                                      "positive interjection about an annoying situation") for h in hits)
        if interjection_only and strong_negative == 0:
            # "Oh great, I passed the exam!" - real praise beyond the opening word means sincere
            first_words = {i for i, t in enumerate(toks[:4])}
            sincere = [t for i, t in enumerate(toks) if t.valence > 0 and i not in first_words]
            if sincere or not has_neg_situation:
                return set()
        notes.append("Possible sarcasm (" + ", ".join(dict.fromkeys(hits)) + "): positive words treated as negative.")
        return {t.sentence for t in positive}


# ============================================================
# Optional transformer backend
# ============================================================


class HFSentiment:
    def __init__(self, settings: Settings):
        self.model_name = settings.hf_sentiment_model
        self._pipe = None
        self._lock = threading.Lock()
        self.error: Optional[str] = None

    def available(self) -> bool:
        import importlib.util

        return all(importlib.util.find_spec(m) for m in ("transformers", "torch"))

    def probs(self, text: str) -> dict:
        with self._lock:
            if self._pipe is None:
                from transformers import pipeline

                self._pipe = pipeline("sentiment-analysis", model=self.model_name, top_k=None)
            out = self._pipe(text[:2000])
        rows = out[0] if out and isinstance(out[0], list) else out
        probs = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        for r in rows:
            lab = str(r["label"]).lower()
            lab = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}.get(lab, lab)
            if lab in probs:
                probs[lab] = float(r["score"])
        return probs


# ============================================================
# Service
# ============================================================


class LLMSentiment:
    SYSTEM = ("You are a sentiment classifier for short everyday texts in any language, including "
              "Hinglish (Hindi-English mixed). Consider negation, sarcasm, contrast ('good at first, "
              "terrible now' = the current state matters most) and implied sentiment. Labels: Positive, "
              "Neutral, Negative, Mixed (clear praise AND clear criticism of different things). Reply with "
              "ONLY a JSON object: {\"label\": ..., \"confidence\": 0-1, \"phrases\": [up to 4 key "
              "phrases copied from the text], \"reason\": one short sentence}.")

    def __init__(self, settings: Settings, client=None):
        self.settings = settings
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from .llm import LLMClient

            self._client = LLMClient(self.settings)
        return self._client

    def classify(self, text: str) -> dict:
        import json as _json

        reply = self.client.complete(self.SYSTEM, text[:4000], temperature=0.0, max_tokens=300)
        m = re.search(r"\{.*\}", reply, re.S)
        if not m:
            from .errors import ProviderError

            raise ProviderError(f"Unparseable LLM sentiment answer: {reply[:120]}", provider="llm")
        data = _json.loads(m.group(0))
        label = str(data.get("label", "")).capitalize()
        if label not in ("Positive", "Neutral", "Negative", "Mixed"):
            from .errors import ProviderError

            raise ProviderError(f"LLM returned an unknown label {label!r}", provider="llm")
        return {"label": label, "confidence": float(data.get("confidence", 0.7)),
                "phrases": [str(p) for p in data.get("phrases", [])][:4], "reason": str(data.get("reason", ""))}


class SentimentService:
    def __init__(self, settings: Optional[Settings] = None, llm_client=None):
        self.settings = settings or get_settings()
        self.rules = RuleSentimentEngine()
        self.hf = HFSentiment(self.settings) if self.settings.sentiment_backend in ("hf", "ensemble") else None
        self.llm = LLMSentiment(self.settings, llm_client) if self.settings.sentiment_backend == "llm" else None

    def analyze(self, text: str, *, translate_fallback: bool = True) -> SentimentResult:
        if not isinstance(text, str):
            raise TypeError("Text must be a string.")
        if not text.strip():
            raise InputError("Please enter some text.")
        result = self.rules.analyze(text)

        # Text in a language the lexicons do not cover (e.g. Japanese): analyse an English translation.
        if translate_fallback and not result.signals and self._foreign(text):
            translated = self._to_english(text)
            if translated:
                again = self.rules.analyze(translated)
                if again.signals:
                    again.notes.insert(0, f"Analysed via English translation: “{translated[:120]}”")
                    again.method += " (via translation)"
                    result = again

        if self.hf is not None:
            result = self._with_transformer(text, result)
        elif self.llm is not None:
            result = self._with_llm(text, result)
        return result

    def _with_llm(self, text: str, rule: SentimentResult) -> SentimentResult:
        try:
            out = self.llm.classify(text)
        except Exception as exc:
            rule.notes.append(f"LLM sentiment backend failed ({exc}); showing the offline engine's result.")
            return rule
        if out["label"] != rule.label:
            rule.notes.append(f"Offline lexicon engine said {rule.label} ({rule.confidence:.0%}).")
        rule.label = out["label"]
        rule.confidence = round(max(0.0, min(1.0, out["confidence"])), 3)
        if out["reason"]:
            rule.notes.insert(0, out["reason"])
        known = {s.phrase.lower() for s in rule.signals}
        for p in out["phrases"]:
            if p.lower() not in known:
                rule.signals.append(SentimentSignal(phrase=p, weight=0.0, effect="highlighted by LLM"))
        rule.method = f"LLM ({self.llm.client.label}) + lexicon explanations"
        return rule

    @staticmethod
    def _foreign(text: str) -> bool:
        from .lid_service import detect_script

        script = detect_script(text)
        if script not in ("Latin", "Devanagari", "Unknown"):
            return True
        if script == "Latin" and len(text.split()) >= 3:
            try:
                from .lid_service import get_lid_service

                info = get_lid_service().detect(text)
                return info.reliable and info.code not in ("eng", "hinglish", "hin_rom")
            except Exception:
                return False
        return False

    @staticmethod
    def _to_english(text: str) -> Optional[str]:
        try:
            from .translation import get_translation_service

            svc = get_translation_service()
            if not svc.engines_ready():
                return None
            res = svc.translate(text, target="eng", allow_gloss=False)
            return res.text if res.status == "ok" else None
        except Exception as exc:
            log.warning("sentiment.translate_failed", error=str(exc))
            return None

    def _with_transformer(self, text: str, rule: SentimentResult) -> SentimentResult:
        if not self.hf.available():
            rule.notes.append("Transformer backend requested but transformers/torch are not installed.")
            return rule
        try:
            p = self.hf.probs(text)
        except Exception as exc:
            rule.notes.append(f"Transformer backend failed: {exc}")
            return rule
        if self.settings.sentiment_backend == "hf" and rule.label != "Mixed":
            label = max(p, key=p.get).capitalize()
            rule.label, rule.confidence = label, round(max(p.values()), 3)
            rule.method = f"Transformer ({self.hf.model_name}) + lexicon explanations"
            return rule
        # ensemble: average the transformer with a probability view of the rule score
        s = rule.score
        rp = {"positive": max(0.0, s), "negative": max(0.0, -s), "neutral": 1 - abs(s)}
        mix = {k: 0.5 * p[k] + 0.5 * rp[k] for k in p}
        if rule.label != "Mixed":
            rule.label = max(mix, key=mix.get).capitalize()
            rule.confidence = round(max(mix.values()), 3)
        rule.method = f"Ensemble: lexicon + {self.hf.model_name}"
        return rule


_service: Optional[SentimentService] = None


def get_sentiment_service() -> SentimentService:
    global _service
    if _service is None:
        _service = SentimentService()
    return _service


def _reset_singletons():
    global _service
    _service = None
