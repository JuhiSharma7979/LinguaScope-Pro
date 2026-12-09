"""
Supervised code-switching models trained on REAL code-switched corpora.

  * MixDetector  decides whether a sentence is code-mixed.  It uses only
                 language-pair-independent features (how the words disagree
                 with the sentence language, how often the language changes,
                 how confident the word scores are ...), so it also works on
                 pairs it was not trained on (tested zero-shot on Frisian-Dutch).
  * PairTagger   domain-adapted word tagger for one language pair (for
                 example Turkish-German): character n-grams, neighbouring words
                 and the language-ID scores of the word and its neighbours.

    python codemix_models.py            # trains both, writes outputs/codemix_models.joblib
"""
import os
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from codemix import _WORDLIKE, tokenize, viterbi

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
PATH = os.path.join(OUT, "codemix_models.joblib")
TAG2LABEL = {"tr": "tur", "de": "deu", "fy": "fry", "nl": "nld", "en": "eng"}
MONO_NEG = ["tur", "deu", "nld", "fry", "eng", "fra", "spa", "ita", "por", "swe", "dan"]


# ----------------------------------------------------------------------------
# sentence-level detector
# ----------------------------------------------------------------------------
def sentence_features(an, text):
    """Pair-independent description of how mixed a sentence looks."""
    m = an.model
    toks = [t for t, w in tokenize(text) if w]
    n = len(toks)
    if n == 0:
        return [0.0] * 16
    probs = m.predict_proba([text])[0]
    order = np.argsort(-probs)[:5]
    top = probs[order]
    ent = float(-(top * np.log(top + 1e-9)).sum())
    cands = [m.classes_[i] for k, i in enumerate(order[:3]) if k == 0 or probs[i] >= 0.01]
    if "eng" not in cands:
        cands.append("eng")
    idx = [an._cls_index[c] for c in cands]
    z = m.decision_function(toks)[:, idx] * m.temperature_
    z = z - z.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    best = lp.argmax(1)
    conf = np.exp(lp.max(1))
    top1 = cands[0]
    raw_other = float(np.mean([cands[b] != top1 for b in best]))
    long_ = [i for i, t in enumerate(toks) if len(t) >= 3]
    raw_other_long = float(np.mean([cands[best[i]] != top1 for i in long_])) if long_ else 0.0
    prior = np.log(np.clip(probs[idx], 1e-6, 1))
    path = viterbi(lp + an.prior_weight * prior, an.switch_penalty)
    labs = [cands[s] for s in path]
    cnt = {l: labs.count(l) for l in set(labs)}
    dom = max(cnt, key=cnt.get)
    minority = 1 - cnt[dom] / n
    sw = sum(a != b for a, b in zip(labs, labs[1:]))
    return [n, float(np.mean([len(t) for t in toks])), float(top[0]),
            float(top[1]) if len(top) > 1 else 0.0, ent, raw_other, raw_other_long,
            minority, sw, sw / max(n - 1, 1), len(cnt), float(conf.mean()),
            float((conf < 0.6).mean()), n - cnt[dom], float(top1 == dom), float(lp.max(1).min())]


class MixDetector:
    def __init__(self, threshold=0.5):
        self.clf = None
        self.threshold = threshold

    def fit(self, an, mixed_texts, mixed_labels, negative_texts):
        X = [sentence_features(an, t) for t in list(mixed_texts) + list(negative_texts)]
        y = list(mixed_labels) + [0] * len(negative_texts)
        self.clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0)
        self.clf.fit(np.array(X), np.array(y))
        return self

    def proba(self, an, texts):
        return self.clf.predict_proba(np.array([sentence_features(an, t) for t in texts]))[:, 1]

    def predict_one(self, an, text):
        return float(self.proba(an, [text])[0]) >= self.threshold


# ----------------------------------------------------------------------------
# domain-adapted word tagger for one language pair
# ----------------------------------------------------------------------------
class PairTagger:
    def __init__(self, pair):
        self.pair = tuple(pair)
        self.hasher = FeatureHasher(n_features=2 ** 19, input_type="string", alternate_sign=False)
        self.clf = None

    def _features(self, model, words):
        cls = {c: i for i, c in enumerate(model.classes_)}
        low = [w.lower() for w in words]
        dec = model.decision_function(words) * model.temperature_
        d = dec[:, cls[self.pair[0]]] - dec[:, cls[self.pair[1]]]
        out = []
        for i, w in enumerate(low):
            p = low[i - 1] if i else "<s>"
            nx = low[i + 1] if i + 1 < len(low) else "</s>"
            f = ["w=" + w, "p=" + p, "n=" + nx, "pw=" + p + "_" + w, "wn=" + w + "_" + nx,
                 "s2=" + w[-2:], "s3=" + w[-3:], "p2=" + w[:2]]
            b = "^" + w + "$"
            for k in (1, 2, 3, 4):
                f += ["c=" + b[j:j + k] for j in range(len(b) - k + 1)]
            f.append("lid=%d" % int(np.clip(round(d[i] * 2), -8, 8)))
            f.append("lidp=%d" % int(np.clip(round(d[i - 1] * 2), -8, 8)) if i else "lidp=s")
            f.append("lidn=%d" % int(np.clip(round(d[i + 1] * 2), -8, 8)) if i + 1 < len(low) else "lidn=e")
            out.append(f)
        return out

    def fit(self, model, rows):
        """rows: list of (words, gold_labels) ; gold in pair or None."""
        X, y = [], []
        for words, gold in rows:
            for f, g in zip(self._features(model, words), gold):
                if g in self.pair:
                    X.append(f)
                    y.append(1 if g == self.pair[0] else 0)
        self.clf = LogisticRegression(C=2, max_iter=300, solver="liblinear")
        self.clf.fit(self.hasher.transform(X), np.array(y))
        return self

    def predict(self, model, words):
        sc = self.clf.predict(self.hasher.transform(self._features(model, words)))
        return [self.pair[0] if s == 1 else self.pair[1] for s in sc]


# ----------------------------------------------------------------------------
def corpus_rows(source):
    """Per-sentence (id, split, words, gold labels) for a real corpus."""
    cs = pd.read_csv(os.path.join(BASE, "data", "codeswitch_real.csv"))
    tok = pd.read_csv(os.path.join(BASE, "data", "codeswitch_tokens.csv"), keep_default_na=False)
    tok = tok[tok.source == source]
    groups = {sid: g.sort_values("pos") for sid, g in tok.groupby("sent_id")}
    rows = []
    for sid, split in zip(cs[cs.source == source]["id"], cs[cs.source == source]["split"]):
        g = groups.get(sid)
        if g is None:
            continue
        toks, lang = g["token"].tolist(), g["lang"].tolist()
        isw = [bool(_WORDLIKE.match(t)) and not t.isdigit() for t in toks]
        words = [t for t, w in zip(toks, isw) if w]
        gold = [TAG2LABEL.get(l) for l, w in zip(lang, isw) if w]
        if words:
            rows.append((sid, split, words, gold))
    return rows


def train_all(an):
    """Train the deployed models (SAGT train+val only, no test data)."""
    data = pd.read_csv(os.path.join(BASE, "data", "language_dataset.csv"))
    cs = pd.read_csv(os.path.join(BASE, "data", "codeswitch_real.csv"))
    sagt = cs[(cs.source == "SAGT") & cs.split.isin(["train", "val"])]
    neg = data[(data.split == "train") & data.label.isin(MONO_NEG)].sample(2500, random_state=1)
    det = MixDetector().fit(an, sagt.text, sagt.is_mixed, neg.text)
    taggers = {}
    for source, pair in (("SAGT", ("tur", "deu")), ("FAME", ("fry", "nld"))):
        rows = corpus_rows(source)
        use = [(w, g) for _, sp, w, g in rows if source == "FAME" or sp in ("train", "val")]
        taggers[pair] = PairTagger(pair).fit(an.model, use)
    return {"detector": det, "pair_taggers": taggers}


def main():
    import json

    from codemix import CodeMixAnalyzer
    from linguascope import get_hinglish, load_model

    params = (3.0, 0.3, 0.005)
    res = os.path.join(OUT, "results.json")
    if os.path.exists(res):
        try:
            params = tuple(json.load(open(res, encoding="utf-8"))["codemix"]["auto_params"])
        except Exception:
            pass
    an = CodeMixAnalyzer(load_model(), get_hinglish())
    an.switch_penalty, an.prior_weight, an.min_prob = params
    models = train_all(an)
    joblib.dump(models, PATH, compress=3)
    print("saved", PATH, f"({os.path.getsize(PATH) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
