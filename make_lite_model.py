"""
Build a LIGHTWEIGHT model by pruning each language to its largest weights.

    python make_lite_model.py            # keeps 5,000 weights per language -> outputs/model_lite.joblib

The full model keeps up to 60,000 weights per language.  The weights of each language are ranked by
magnitude and only the largest are kept - exactly the operation used during training - and the
confidence temperature is re-fitted on the validation set.  Use the lite model on phones or small
devices:   LINGUASCOPE_LITE=1 python linguascope_cli.py detect "Bonjour"   (detection only)
"""
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import f1_score

from lid_model import LIDModel

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")


def prune(model, keep):
    coef = model.coef_.tocsr()
    rows = []
    for i in range(coef.shape[0]):
        r = coef.getrow(i)
        if r.nnz > keep:
            top = np.argpartition(-np.abs(r.data), keep)[:keep]
            r = sp.csr_matrix((r.data[top], r.indices[top], [0, keep]), shape=r.shape)
        rows.append(r)
    lite = copy.copy(model)
    lite.coef_ = sp.vstack(rows, format="csr").astype(np.float32)
    lite.__dict__.pop("_coef_t", None)
    return lite


def assurance(model, val, test):
    out = {}
    pv, pt = model.predict_proba(val["text"].tolist()), model.predict_proba(test["text"].tolist())
    cl = np.array(model.classes_)
    cv, ov = pv.max(1), cl[pv.argmax(1)] == val["label"].values
    ct, ot = pt.max(1), cl[pt.argmax(1)] == test["label"].values
    for name, target in (("standard", 0.99), ("high", 0.995), ("very_high", 0.999)):
        tau = 1.0
        for t in np.round(np.arange(0.30, 1.0001, 0.005), 3):
            m = cv >= t
            if m.sum() >= 200 and ov[m].mean() >= target:
                tau = float(t)
                break
        a = ct >= tau
        out[name] = {"target_accuracy": target, "threshold": tau, "test_coverage": float(a.mean()),
                     "test_accuracy_when_answered": float(ot[a].mean()), "test_answered": int(a.sum())}
    return out


def main(keep=5000):
    data = pd.read_csv(os.path.join(BASE, "data", "language_dataset.csv"))
    val, test = data[data.split == "val"], data[data.split == "test"]
    full = LIDModel.load(os.path.join(OUT, "model.joblib"))
    lite = prune(full, keep)
    lite.calibrate(val["text"].tolist(), val["label"].tolist())
    path = os.path.join(OUT, "model_lite.joblib")
    lite.save(path)
    json.dump(assurance(lite, val, test), open(os.path.join(OUT, "assurance_levels_lite.json"), "w"), indent=2)
    texts = test["text"].tolist()
    res = {}
    for name, m, p in (("full", full, os.path.join(OUT, "model.joblib")), ("lite", lite, path)):
        m.predict(texts[:50])
        t0 = time.time()
        m.predict(texts[:3000])
        speed = 3000 / (time.time() - t0)
        pred = m.predict(texts)
        res[name] = {"accuracy": float((pred == test["label"].values).mean()),
                     "macro_f1": float(f1_score(test["label"], pred, average="macro")),
                     "size_mb": os.path.getsize(p) / 1e6, "weights_per_language": keep if name == "lite" else 60000,
                     "sentences_per_sec": float(speed)}
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items()})
    json.dump(res, open(os.path.join(OUT, "lite_model.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
