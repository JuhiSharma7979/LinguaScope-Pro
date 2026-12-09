"""
Compact, fast language-identification model.

Pipeline
    text -> normalise -> hashed character n-grams (1-5, word-bounded)
         + hashed word unigrams -> sub-linear TF-IDF -> L2 norm
         -> one linear SVM per language (one-vs-rest), weights pruned to a
            sparse matrix -> softmax with a calibrated temperature
            -> language + confidence + top-k alternatives

Why this design
    * Hashing keeps the model small and removes the need to store a
      vocabulary (important when 100+ languages are supported).
    * Pruned sparse weights keep the saved model a few MB, so the app starts
      instantly and runs on an ordinary laptop with no GPU.
    * Everything is plain scikit-learn / numpy / scipy: fully offline.
"""

import os
import re
import unicodedata

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.svm import LinearSVC

CHAR_FEATURES = 2 ** 21
WORD_FEATURES = 2 ** 19

_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_NUM = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")


def preprocess(text):
    """Light normalisation that is safe for every script."""
    text = unicodedata.normalize("NFKC", str(text))
    text = _URL.sub(" ", text)
    text = _NUM.sub("0", text)
    return _SPACE.sub(" ", text).strip().lower()


class LIDModel:
    """Language identifier with calibrated confidence."""

    def __init__(self, keep_per_class=60000, C=0.5, ngram_max=5, max_iter=40):
        self.keep_per_class = keep_per_class
        self.C = C
        self.ngram_max = ngram_max
        self.max_iter = max_iter
        self.classes_ = None
        self.coef_ = None          # sparse (n_classes x n_features), float32
        self.intercept_ = None
        self.idf_ = None
        self.temperature_ = 1.0
        self._build_vectorizers()

    # ------------------------------------------------------------------
    def _build_vectorizers(self):
        self._char = HashingVectorizer(
            analyzer="char_wb", ngram_range=(1, self.ngram_max),
            n_features=CHAR_FEATURES, alternate_sign=False, norm=None,
            lowercase=False, dtype=np.float32)
        self._word = HashingVectorizer(
            analyzer="word", token_pattern=r"(?u)\b\w+\b",
            n_features=WORD_FEATURES, alternate_sign=False, norm=None,
            lowercase=False, dtype=np.float32)

    def _counts(self, texts):
        clean = [preprocess(t) for t in texts]
        return sp.hstack([self._char.transform(clean),
                          self._word.transform(clean)], format="csr")

    def _tfidf(self, counts):
        counts = counts.copy()
        counts.data = 1.0 + np.log(counts.data)          # sub-linear tf
        counts = counts.multiply(self.idf_).tocsr()       # idf
        norms = np.sqrt(counts.multiply(counts).sum(axis=1)).A1
        norms[norms == 0] = 1.0
        return sp.diags(1.0 / norms).dot(counts).tocsr().astype(np.float32)

    def transform(self, texts):
        return self._tfidf(self._counts(texts))

    # ------------------------------------------------------------------
    def fit(self, texts, labels, val_texts=None, val_labels=None, verbose=True,
            checkpoint_dir=None):
        labels = np.asarray(labels)
        self.classes_ = np.array(sorted(set(labels)))
        counts = self._counts(texts)
        n_docs = counts.shape[0]
        df = np.bincount(counts.indices, minlength=counts.shape[1])
        self.idf_ = (np.log((1 + n_docs) / (1 + df)) + 1).astype(np.float32)
        X = self._tfidf(counts)
        del counts

        rows, intercepts = [], []
        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)
        for i, cls in enumerate(self.classes_):
            ck = os.path.join(checkpoint_dir, f"{cls}.npz") if checkpoint_dir else None
            if ck and os.path.exists(ck):                 # resume after interruption
                z = np.load(ck)
                rows.append(sp.csr_matrix((z["data"], z["indices"], z["indptr"]),
                                          shape=(1, X.shape[1])))
                intercepts.append(float(z["b"]))
                continue
            y = (labels == cls).astype(np.int8)
            svm = LinearSVC(C=self.C, class_weight="balanced", tol=1e-3,
                            max_iter=self.max_iter)
            svm.fit(X, y)
            w = svm.coef_.ravel().astype(np.float32)
            k = min(self.keep_per_class, np.count_nonzero(w))
            if k < w.size:
                keep = np.argpartition(np.abs(w), -k)[-k:]
                pruned = np.zeros_like(w)
                pruned[keep] = w[keep]
                w = pruned
            row = sp.csr_matrix(w)
            rows.append(row)
            intercepts.append(float(svm.intercept_[0]))
            if ck:
                np.savez(ck, data=row.data, indices=row.indices, indptr=row.indptr,
                         b=intercepts[-1])
            if verbose and (i + 1) % 10 == 0:
                print(f"    trained {i + 1}/{len(self.classes_)} language models",
                      flush=True)
        self.coef_ = sp.vstack(rows, format="csr").astype(np.float32)
        self.intercept_ = np.asarray(intercepts, dtype=np.float32)

        if val_texts is not None:
            self.calibrate(val_texts, val_labels)
        return self

    # ------------------------------------------------------------------
    def decision_function(self, texts):
        X = self.transform(texts)
        coef_t = getattr(self, "_coef_t", None)
        if coef_t is None:                      # cache the transpose once
            coef_t = self._coef_t = self.coef_.T.tocsr()
        return X.dot(coef_t).toarray() + self.intercept_

    def calibrate(self, texts, labels):
        """Pick the softmax temperature that minimises validation log-loss."""
        scores = self.decision_function(texts)
        idx = {c: i for i, c in enumerate(self.classes_)}
        y = np.array([idx[l] for l in labels])
        best, best_t = None, 1.0
        for t in np.linspace(1, 40, 79):
            z = scores * t
            z = z - z.max(axis=1, keepdims=True)
            logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
            nll = -logp[np.arange(len(y)), y].mean()
            if best is None or nll < best:
                best, best_t = nll, t
        self.temperature_ = float(best_t)

    def predict_proba(self, texts):
        z = self.decision_function(texts) * self.temperature_
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, texts):
        return self.classes_[np.argmax(self.decision_function(texts), axis=1)]

    def predict_top_k(self, text, k=3):
        p = self.predict_proba([text])[0]
        order = np.argsort(-p)[:k]
        return [(self.classes_[i], float(p[i])) for i in order]

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_coef_t", None)              # derived; rebuilt on first use
        return state

    # ------------------------------------------------------------------
    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path)
