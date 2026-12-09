"""
Code-switching (mixed-language text) analysis.

For a sentence such as "Kal meeting 5 baje hai, please time pe aana" or the
real Turkish-German "Em ben hep DVD baktim ondan sonra Vokabel habe ich
gelernt" the analyzer returns

    * the language of EVERY word,
    * the share of each language, the dominant language,
    * the number of language switches,
    * whether the sentence is genuinely code-mixed.

How it works
    1. The sentence-level language model proposes the 3 most likely languages.
    2. Every word is scored by the same model, restricted to those candidates
       (plus the sentence-level probability as a prior).
    3. A Viterbi pass with a switch penalty smooths the word labels, because
       real speakers do not change language at every word.
    4. Devanagari words are tagged Hindi directly; Latin-script words are tagged
       with the Hinglish tagger (romanised Hindi vs English) when the sentence
       looks like Hinglish.
"""

import re

import numpy as np

from languages import display_name

TOKEN = re.compile(r"https?://\S+|www\.\S+|@\w+|#\w+|\w+(?:['\u2019]\w+)*|[^\w\s]",
                   re.UNICODE)
_DEV = re.compile(r"[\u0900-\u097F]")
_WORDLIKE = re.compile(r"^\w+(?:['\u2019]\w+)*$", re.UNICODE)

HIN_ROM = "hin_rom"          # romanised Hindi label used inside this module
EXTRA_NAMES = {HIN_ROM: "Hindi (romanised)", "other": "Other / non-word"}


def label_name(label):
    return EXTRA_NAMES.get(label) or display_name(label)


def tokenize(text):
    """Return list of (token, is_word)."""
    out = []
    for tok in TOKEN.findall(str(text)):
        is_word = bool(_WORDLIKE.match(tok)) and not tok.isdigit() \
            and not tok.startswith(("http", "www", "@", "#"))
        out.append((tok, is_word))
    return out


def viterbi(log_scores, switch_penalty):
    """
    log_scores: (n_tokens x n_states) array of log-evidence.
    Returns the best state index per token with a penalty for each switch.
    """
    n, k = log_scores.shape
    if n == 0:
        return []
    best = log_scores[0].copy()
    back = np.zeros((n, k), dtype=np.int32)
    for i in range(1, n):
        stay = best
        switch = best.max() - switch_penalty
        arg_best = int(np.argmax(best))
        new = np.empty(k)
        for s in range(k):
            if stay[s] >= switch:
                new[s] = stay[s] + log_scores[i, s]
                back[i, s] = s
            else:
                new[s] = switch + log_scores[i, s]
                back[i, s] = arg_best
        best = new
    path = [int(np.argmax(best))]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return path[::-1]


class CodeMixAnalyzer:
    def __init__(self, model, hinglish=None, switch_penalty=2.0,
                 prior_weight=0.3, top_k=3, min_minority=0.10, min_tokens=2,
                 min_prob=0.02, hinglish_penalty=1.5):
        self.model = model
        self.hinglish = hinglish
        self.switch_penalty = switch_penalty
        self.prior_weight = prior_weight
        self.top_k = top_k
        self.min_minority = min_minority
        self.min_tokens = min_tokens
        self.min_prob = min_prob
        self.hinglish_penalty = hinglish_penalty
        self._cls_index = {c: i for i, c in enumerate(model.classes_)}
        self.detector = None
        self.pair_taggers = {}
        self._last_hinglish = False
        self._last_pair = None
        self.pair_top_n = 5

    def attach(self, models):
        """Use the supervised models from codemix_models.py (detector, pair taggers)."""
        self.detector = models.get("detector")
        self.pair_taggers = models.get("pair_taggers", {})
        return self

    # ------------------------------------------------------------------
    def _candidates(self, text, extra=None):
        probs = self.model.predict_proba([text])[0]
        order = np.argsort(-probs)[: self.top_k]
        # always keep the best language; keep the others only if plausible
        cands = [self.model.classes_[i] for n, i in enumerate(order)
                 if n == 0 or probs[i] >= self.min_prob]
        for lab in (extra or ()):
            if lab not in cands and lab in self._cls_index:
                cands.append(lab)
        return cands, probs

    def _tag_with_model(self, words, cands, probs):
        idx = [self._cls_index[c] for c in cands]
        z = self.model.decision_function(words)[:, idx] * self.model.temperature_
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        prior = np.log(np.clip(probs[idx], 1e-6, 1))
        prior = prior - np.log(np.exp(prior).sum())
        scores = logp + self.prior_weight * prior
        path = viterbi(scores, self.switch_penalty)
        return [cands[s] for s in path]

    def _tag_hinglish(self, words):
        ev = np.array(self.hinglish.scores(words))
        scores = np.stack([-ev, ev], axis=1)            # state 0 = eng, 1 = hin_rom
        path = viterbi(scores, self.hinglish_penalty)
        return [HIN_ROM if s == 1 else "eng" for s in path]

    def _looks_hinglish(self, words):
        if self.hinglish is None or not words:
            return False
        ev = np.array(self.hinglish.scores(words))
        strong = float((ev >= 2.0).sum())
        return strong >= 1 and strong / len(words) >= 0.15

    # ------------------------------------------------------------------
    def tag_words(self, words, text=None, candidates=None):
        """Label for every word in an already tokenised sentence."""
        if not words:
            return []
        text = text if text is not None else " ".join(words)
        dev = [bool(_DEV.search(w)) for w in words]
        latin_idx = [i for i, d in enumerate(dev) if not d]
        self._last_hinglish = False
        self._last_pair = None
        if candidates:
            key = tuple(c for c in candidates)
            tagger = self.pair_taggers.get(key) or self.pair_taggers.get(key[::-1])
            if tagger is not None and not any(dev):
                return tagger.predict(self.model, words)
        if candidates:
            cands = [c for c in candidates if c in self._cls_index]
            _, probs = self._candidates(text)
        else:
            cands, probs = self._candidates(text, extra=["eng"])
            # automatic pair detection: if the sentence's likely languages contain a pair for
            # which a domain-adapted tagger exists, use that tagger
            if self.pair_taggers and not any(dev):
                top = {self.model.classes_[i] for i in np.argsort(-probs)[: self.pair_top_n]}
                for pair, tagger in self.pair_taggers.items():
                    if set(pair) <= top:
                        self._last_pair = pair
                        return tagger.predict(self.model, words)
        out = [None] * len(words)
        use_hinglish = False
        if self.hinglish is not None and latin_idx:
            lat_words = [words[i] for i in latin_idx]
            use_hinglish = ("hin" in cands or "eng" in cands) and \
                self._looks_hinglish(lat_words)
            if candidates and not {"hin", "eng"} <= set(candidates):
                use_hinglish = False
        self._last_hinglish = use_hinglish
        for i, d in enumerate(dev):
            if d:
                out[i] = "hin"
        if latin_idx:
            lat = [words[i] for i in latin_idx]
            tagged = (self._tag_hinglish(lat) if use_hinglish
                      else self._tag_with_model(lat, cands, probs))
            for i, lab in zip(latin_idx, tagged):
                out[i] = lab
        return out

    def tag(self, text, candidates=None):
        """Return [(token, label_or_None)] ; label None for non-words."""
        toks = tokenize(text)
        word_pos = [i for i, (_, w) in enumerate(toks) if w]
        labels = [None] * len(toks)
        wl = self.tag_words([toks[i][0] for i in word_pos], text, candidates)
        for pos, lab in zip(word_pos, wl):
            labels[pos] = lab
        return [(toks[i][0], labels[i]) for i in range(len(toks))]

    # ------------------------------------------------------------------
    def analyze(self, text, candidates=None):
        tagged = self.tag(text, candidates)
        word_labels = [l for _, l in tagged if l]
        counts = {}
        for l in word_labels:
            counts[l] = counts.get(l, 0) + 1
        total = sum(counts.values())
        if not total:
            return {"tokens": tagged, "languages": [], "dominant": None,
                    "is_code_mixed": False, "switches": 0, "pattern": "n/a",
                    "minority_share": 0.0}
        dominant = max(counts, key=counts.get)
        minority = 1.0 - counts[dominant] / total
        switches = sum(1 for a, b in zip(word_labels, word_labels[1:]) if a != b)
        significant = [l for l, c in counts.items()
                       if c >= self.min_tokens and c / total >= self.min_minority]
        mixed = len(significant) >= 2

        # romanised + native Hindi are the same language for the report
        def fam(l):
            return "hin" if l == HIN_ROM else l

        mixed = mixed and len({fam(l) for l in significant}) >= 2
        langs = sorted(counts, key=counts.get, reverse=True)
        detector_used = False
        if self.detector is not None and not candidates and not self._last_hinglish:
            # supervised decision for non-Hinglish text (trained on real code-switched corpora)
            detector_used = True
            mixed = bool(self.detector.predict_one(self, text))
            if mixed and len(significant) < 2:
                significant = langs[:1]
        if mixed:
            names = [label_name(l) for l in significant]
            pattern = " + ".join(names)
            if detector_used and len(names) < 2:
                pattern = names[0] + " + another language"
            if {"eng"} <= set(significant) and ({"hin", HIN_ROM} & set(significant)):
                pattern = "Hindi-English (Hinglish)"
        else:
            pattern = label_name(dominant) + " (single language)"
        return {
            "tokens": tagged,
            "languages": [(label_name(l), counts[l] / total) for l in langs],
            "dominant": dominant,
            "is_code_mixed": bool(mixed),
            "switches": int(switches),
            "pattern": pattern,
            "minority_share": float(minority),
        }
