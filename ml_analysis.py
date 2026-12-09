"""
Machine-learning analysis of the language-identification model.

    python ml_analysis.py               # all stages (about 25 minutes on one CPU core, resumable)
    python ml_analysis.py --stage stats # one stage: stats | curve | sweep | ngrams | errors | report

Stages
  stats   bootstrap 95% confidence intervals and an exact McNemar test (SVM vs FastText)
  curve   learning curve: accuracy as the training set grows
  sweep   hyper-parameter sensitivity: regularisation C, n-gram length, weight pruning
  ngrams  interpretability: the character n-grams with the largest SVM weights per language
  errors  error analysis: where and why the model is wrong
  report  tables (CSV + PNG) and figures from the cached results

Every stage caches its result in outputs/ml_analysis/*.json, so an interrupted run resumes.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from languages import display_name
from lid_model import LIDModel, preprocess

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
AN = os.path.join(OUT, "ml_analysis")
SEED = 7
NAVY, TEAL, ORANGE = "#1F3A5F", "#2A9D8F", "#E76F51"


def cache(name):
    return os.path.join(AN, name + ".json")


def done(name):
    return os.path.exists(cache(name))


def save(name, obj):
    os.makedirs(AN, exist_ok=True)
    with open(cache(name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)


def load(name):
    return json.load(open(cache(name), encoding="utf-8"))


def splits():
    from train import load_splits
    return load_splits()


def macro_f1(y, p, k):
    """Macro-F1 from integer labels (fast; used inside the bootstrap)."""
    tp = np.bincount(y[y == p], minlength=k).astype(float)
    t, q = np.bincount(y, minlength=k), np.bincount(p, minlength=k)
    present = t > 0
    return float(np.mean((2 * tp[present]) / np.maximum(t[present] + q[present], 1)))


def stage_stats():
    """Bootstrap confidence intervals and McNemar test between the SVM and FastText."""
    import fasttext
    from scipy.stats import binomtest
    from train import augment

    from linguascope import load_model
    train, val, test = splits()
    model = load_model()
    classes = list(model.classes_)
    idx = {c: i for i, c in enumerate(classes)}
    y = np.array([idx[c] for c in test["label"]])
    p_svm = np.array([idx[c] for c in model.predict(test["text"].tolist())])
    aug = augment(train)
    tmp = os.path.join(AN, "_ft.txt")
    os.makedirs(AN, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        for t, l in zip(aug.text, aug.label):
            f.write(f"__label__{l} {preprocess(t).replace(chr(10), ' ')}\n")
    ft = fasttext.train_supervised(input=tmp, dim=64, minn=1, maxn=5, epoch=15, lr=0.6,
                                   loss="softmax", thread=1, bucket=1000000, verbose=0)
    os.remove(tmp)
    labs, _ = ft.predict([preprocess(t).replace("\n", " ") for t in test["text"]], k=1)
    p_ft = np.array([idx[l[0].replace("__label__", "")] for l in labs])
    k = len(classes)
    rng = np.random.RandomState(SEED)
    n = len(y)
    acc_s, acc_f, f1_s, f1_f, diff = [], [], [], [], []
    for _ in range(1000):
        i = rng.randint(0, n, n)
        a_s, a_f = (p_svm[i] == y[i]).mean(), (p_ft[i] == y[i]).mean()
        acc_s.append(a_s)
        acc_f.append(a_f)
        diff.append(a_s - a_f)
        f1_s.append(macro_f1(y[i], p_svm[i], k))
        f1_f.append(macro_f1(y[i], p_ft[i], k))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    ok_s, ok_f = p_svm == y, p_ft == y
    b, c = int((ok_s & ~ok_f).sum()), int((~ok_s & ok_f).sum())
    p_value = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    save("stats", {
        "n_test": int(n), "resamples": 1000,
        "svm": {"accuracy": float(ok_s.mean()), "accuracy_ci": ci(acc_s),
                "macro_f1": macro_f1(y, p_svm, k), "macro_f1_ci": ci(f1_s)},
        "fasttext": {"accuracy": float(ok_f.mean()), "accuracy_ci": ci(acc_f),
                     "macro_f1": macro_f1(y, p_ft, k), "macro_f1_ci": ci(f1_f)},
        "difference_accuracy": float(ok_s.mean() - ok_f.mean()), "difference_ci": ci(diff),
        "mcnemar": {"svm_right_ft_wrong": b, "svm_wrong_ft_right": c, "p_value": p_value}})


def stage_curve():
    train, _, test = splits()
    sizes = [2000, 5000, 10000, 25000, 50000, len(train)]
    rows = load("curve")["rows"] if done("curve") else []
    have = {r["train_sentences"] for r in rows}
    for n in sizes:
        if n in have:
            continue
        sub = train if n >= len(train) else train.sample(n=n, random_state=SEED)
        t0 = time.time()
        m = LIDModel().fit(sub["text"], sub["label"], verbose=False)
        pred = m.predict(test["text"].tolist())
        y = test["label"].values
        idx = {c: i for i, c in enumerate(m.classes_)}
        yi = np.array([idx.get(c, -1) for c in y])
        pi = np.array([idx[c] for c in pred])
        rows.append({"train_sentences": int(n), "accuracy": float((pred == y).mean()),
                     "macro_f1": macro_f1(np.where(yi < 0, 0, yi), pi, len(idx)),
                     "train_seconds": time.time() - t0})
        save("curve", {"rows": rows})
        print(f"  curve n={n}: acc {rows[-1]['accuracy']:.4f}", flush=True)


SWEEP = [("C", 0.1), ("C", 0.5), ("C", 2.0), ("ngram_max", 3), ("ngram_max", 4), ("ngram_max", 5),
         ("keep_per_class", 5000), ("keep_per_class", 20000), ("keep_per_class", 60000)]


def stage_sweep():
    train, val, _ = splits()
    sub = train.sample(n=25000, random_state=SEED)
    vs = val.sample(n=6000, random_state=SEED)
    rows = load("sweep")["rows"] if done("sweep") else []
    have = {(r["parameter"], r["value"]) for r in rows}
    for param, value in SWEEP:
        if (param, value) in have:
            continue
        kw = {"C": 0.5, "ngram_max": 5, "keep_per_class": 60000}
        kw[param] = value
        t0 = time.time()
        m = LIDModel(**kw).fit(sub["text"], sub["label"], verbose=False)
        acc = float((m.predict(vs["text"].tolist()) == vs["label"].values).mean())
        rows.append({"parameter": param, "value": value, "val_accuracy": acc,
                     "model_size_mb": float(m.coef_.nnz * 8 / 1e6), "train_seconds": time.time() - t0})
        save("sweep", {"rows": rows, "train_sentences": 25000, "val_sentences": 6000})
        print(f"  sweep {param}={value}: val acc {acc:.4f}", flush=True)


def stage_ngrams():
    """Largest-weight character n-grams per language (what the model has learned)."""
    from sklearn.feature_extraction.text import HashingVectorizer

    from lid_model import CHAR_FEATURES
    from linguascope import load_model
    train, _, _ = splits()
    model = load_model()
    cls = {c: i for i, c in enumerate(model.classes_)}
    analyzer = model._char.build_analyzer()
    hv = HashingVectorizer(analyzer=lambda d: [d], n_features=CHAR_FEATURES, alternate_sign=False,
                           norm=None, lowercase=False, dtype=np.float32)
    show = ["eng", "fra", "deu", "spa", "por", "ita", "rus", "hin", "bho", "mai", "mag", "jpn", "ara", "tur"]
    out = {}
    for lab in show:
        texts = train[train.label == lab].text.head(3000)
        grams = {}
        for t in texts:
            for g in analyzer(preprocess(t)):
                if 2 <= len(g.strip()) <= 5:
                    grams[g] = grams.get(g, 0) + 1
        cand = [g for g, c in grams.items() if c >= 5]
        if not cand:
            continue
        cols = hv.transform(cand).indices
        w = np.asarray(model.coef_[cls[lab]].todense()).ravel()[cols]
        order = np.argsort(-w)[:10]
        out[display_name(lab)] = [(cand[i].replace(" ", "_"), float(w[i])) for i in order]
    save("ngrams", out)


def stage_errors():
    from languages import family_of

    from linguascope import load_model
    train, _, test = splits()
    model = load_model()
    proba = model.predict_proba(test["text"].tolist())
    pred = np.array(model.classes_)[proba.argmax(1)]
    df = test.copy()
    df["pred"], df["conf"] = pred, proba.max(1)
    wrong = df[df.pred != df.label].copy()
    wrong["same_family"] = [family_of(a) == family_of(b) for a, b in zip(wrong.label, wrong.pred)]
    wrong["short"] = wrong.chars <= 20
    wrong["low_conf"] = wrong.conf < 0.84
    ex = wrong.sort_values("conf", ascending=False).head(12)
    save("errors", {
        "n_errors": int(len(wrong)), "n_test": int(len(df)),
        "share_same_family": float(wrong.same_family.mean()), "share_short": float(wrong.short.mean()),
        "share_below_threshold": float(wrong.low_conf.mean()),
        "confident_mistakes": [{"text": r.text[:90], "true": display_name(r.label), "predicted": display_name(r.pred),
                                "confidence": float(r.conf)} for r in ex.itertuples()]})


def stage_report():
    from evaluate import table_png
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    pct = lambda v: f"{v * 100:.2f}%"
    if done("stats"):
        s = load("stats")
        rows = [["Linear SVM (proposed)", pct(s["svm"]["accuracy"]), f"{pct(s['svm']['accuracy_ci'][0])} to {pct(s['svm']['accuracy_ci'][1])}",
                 pct(s["svm"]["macro_f1"]), f"{pct(s['svm']['macro_f1_ci'][0])} to {pct(s['svm']['macro_f1_ci'][1])}"],
                ["FastText", pct(s["fasttext"]["accuracy"]), f"{pct(s['fasttext']['accuracy_ci'][0])} to {pct(s['fasttext']['accuracy_ci'][1])}",
                 pct(s["fasttext"]["macro_f1"]), f"{pct(s['fasttext']['macro_f1_ci'][0])} to {pct(s['fasttext']['macro_f1_ci'][1])}"]]
        table_png(pd.DataFrame(rows, columns=["Model", "Accuracy", "95% CI", "Macro-F1", "95% CI "]),
                  "Bootstrap confidence intervals (1,000 resamples of the test set)", "ml_confidence_intervals",
                  col_widths=[24, 12, 26, 12, 26], font=11,
                  note=f"McNemar exact test SVM vs FastText: p = {s['mcnemar']['p_value']:.2e} "
                       f"({s['mcnemar']['svm_right_ft_wrong']} vs {s['mcnemar']['svm_wrong_ft_right']} discordant sentences).")
    if done("curve"):
        c = pd.DataFrame(load("curve")["rows"]).sort_values("train_sentences")
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.plot(c.train_sentences, c.accuracy * 100, marker="o", color=TEAL, label="Accuracy")
        ax.plot(c.train_sentences, c.macro_f1 * 100, marker="s", color=ORANGE, label="Macro-F1")
        ax.set_xscale("log")
        ax.set_xlabel("Training sentences (log scale)")
        ax.set_ylabel("Test score (%)")
        ax.set_title("Learning curve", fontweight="bold", color=NAVY)
        ax.grid(alpha=0.3)
        ax.legend()
        os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
        fig.savefig(os.path.join(OUT, "figures", "learning_curve.png"), dpi=170, bbox_inches="tight")
        plt.close(fig)
        c2 = c.copy()
        c2["train_seconds"] = c2.train_seconds.round(0).astype(int)
        table_png(c2.rename(columns={"train_sentences": "Training sentences", "accuracy": "Accuracy",
                                     "macro_f1": "Macro-F1", "train_seconds": "Train time (s)"}),
                  "Learning curve", "ml_learning_curve", pct_cols=("Accuracy", "Macro-F1"), col_widths=[20, 12, 12, 14])
    if done("sweep"):
        w = pd.DataFrame(load("sweep")["rows"])
        w["parameter"] = w.parameter.map({"C": "SVM regularisation C", "ngram_max": "Longest character n-gram",
                                           "keep_per_class": "Weights kept per language"})
        w["value"] = w.value.map(lambda v: str(int(v)) if float(v).is_integer() else str(v))
        w["model_size_mb"] = w.model_size_mb.round(1)
        w["train_seconds"] = w.train_seconds.round(0).astype(int)
        table_png(w.rename(columns={"parameter": "Hyper-parameter", "value": "Value", "val_accuracy": "Validation accuracy",
                                    "model_size_mb": "Model size (MB)", "train_seconds": "Train time (s)"}),
                  "Hyper-parameter sensitivity (25,000 training sentences)", "ml_hyperparameters",
                  pct_cols=("Validation accuracy",), col_widths=[28, 10, 20, 16, 16], font=11)
    if done("ngrams"):
        g = load("ngrams")
        plt.rcParams["font.family"] = ["DejaVu Sans", "FreeSans", "Noto Sans CJK JP"]   # Latin, Devanagari, Japanese
        rows = [[lang, "  ".join(f"{n}" for n, _ in lst[:8])] for lang, lst in g.items()]
        table_png(pd.DataFrame(rows, columns=["Language", "Character n-grams with the largest SVM weights ( _ = space)"]),
                  "What the model learned", "ml_top_ngrams", col_widths=[34, 66], font=11)
        plt.rcParams["font.family"] = ["DejaVu Sans"]
    if done("errors"):
        e = load("errors")
        rows = [["Test sentences", f"{e['n_test']:,}"], ["Wrong predictions", f"{e['n_errors']:,}"],
                ["Errors between languages of the same family", pct(e["share_same_family"])],
                ["Errors on texts of 20 characters or fewer", pct(e["share_short"])],
                ["Errors the confidence gate would have caught (below threshold)", pct(e["share_below_threshold"])]]
        table_png(pd.DataFrame(rows, columns=["Error analysis", "Value"]), "Where the model goes wrong",
                  "ml_error_analysis", col_widths=[60, 14])
    print("report written")


STAGES = {"stats": stage_stats, "curve": stage_curve, "sweep": stage_sweep, "ngrams": stage_ngrams,
          "errors": stage_errors, "report": stage_report}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    os.makedirs(AN, exist_ok=True)
    for name in (list(STAGES) if a.stage == "all" else [a.stage]):
        if name not in ("report", "curve", "sweep") and done(name):   # curve/sweep resume item by item
            print(f"[{name}] cached")
            continue
        print(f"[{name}] running", flush=True)
        STAGES[name]()


if __name__ == "__main__":
    main()
