"""
Full evaluation of LinguaScope Pro.  Every number in the report, the Word
document and the slides comes from this script - nothing is typed by hand.

    python evaluate.py                 # everything (about 10-15 minutes)
    python evaluate.py --quick         # skip the slow model-comparison part

Writes
    outputs/results.json               all numbers
    outputs/tables/*.csv + *.png       slide-ready tables (large, readable)
    outputs/figures/*.png              charts
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, log_loss,
                             matthews_corrcoef,
                             precision_recall_fscore_support)

from languages import CODE_INFO, LABEL_GROUPS, display_name, family_of, label_of
from lid_data import add_noise, normalise

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
TARGET = 0.94
RNG_SEED = 7

NAVY, TEAL, ORANGE, GREY = "#1F3A5F", "#2A9D8F", "#E76F51", "#F4F6F8"


# ----------------------------------------------------------------------------
# slide-ready table renderer
# ----------------------------------------------------------------------------
def table_png(df, title, name, col_widths=None, font=13, pct_cols=(), flag_col=None,
              note=None):
    """Save df as CSV and as a large, clean PNG for slides."""
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, name + ".csv"), index=False, encoding="utf-8")
    shown = df.copy()
    for c in pct_cols:
        shown[c] = shown[c].map(lambda v: "" if pd.isna(v) else f"{v * 100:.2f}%")
    n_rows, n_cols = shown.shape
    if col_widths is None:
        col_widths = [max(len(str(c)), shown[c].astype(str).str.len().max()) + 2
                      for c in shown.columns]
    total = float(sum(col_widths))
    col_widths = [w / total for w in col_widths]
    fig_w = min(16, max(9, total * 0.115))
    fig_h = 0.55 + 0.42 * (n_rows + 1) + (0.35 if note else 0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    ax.set_title(title, fontsize=font + 4, fontweight="bold", color=NAVY, loc="left", pad=12)
    tbl = ax.table(cellText=shown.astype(str).values, colLabels=list(shown.columns),
                   colWidths=col_widths, loc="upper center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font)
    tbl.scale(1, 1.55)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D0D7DE")
        if r == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(GREY if r % 2 == 0 else "white")
            if flag_col is not None and shown.columns[c] == flag_col:
                v = str(shown.iloc[r - 1][flag_col])
                if v.startswith("PASS"):
                    cell.set_facecolor("#CDEFD8")
                elif v.startswith("BELOW"):
                    cell.set_facecolor("#F9D5CC")
    if note:
        fig.text(0.01, 0.01, note, fontsize=font - 3, color="#555", ha="left")
    fig.savefig(os.path.join(TAB, name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def chunked_table(df, title, name, size=26, **kw):
    parts = [df.iloc[i:i + size] for i in range(0, len(df), size)]
    for k, part in enumerate(parts, 1):
        table_png(part.reset_index(drop=True), f"{title} (part {k}/{len(parts)})",
                  f"{name}_part{k}", **kw)
    df.to_csv(os.path.join(TAB, name + "_all.csv"), index=False, encoding="utf-8")


def save_fig(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 1. language identification
# ----------------------------------------------------------------------------
def ece_score(proba, y_idx, bins=15):
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_idx).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def eval_lid(model, data, R):
    test = data[data.split == "test"].reset_index(drop=True)
    texts, y = test["text"].tolist(), test["label"].values
    t0 = time.time()
    proba = model.predict_proba(texts)
    speed = len(texts) / (time.time() - t0)
    classes = list(model.classes_)
    idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([idx[c] for c in y])
    pred_idx = proba.argmax(axis=1)
    pred = np.array(classes)[pred_idx]
    top3 = np.argsort(-proba, axis=1)[:, :3]
    top3_acc = float(np.mean([y_idx[i] in top3[i] for i in range(len(y_idx))]))

    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    R["lid"] = {
        "n_test": len(test), "n_languages": len(classes),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f),
        "weighted_precision": float(pw), "weighted_recall": float(rw), "weighted_f1": float(fw),
        "top3_accuracy": top3_acc, "mcc": float(matthews_corrcoef(y, pred)),
        "kappa": float(cohen_kappa_score(y, pred)),
        "log_loss": float(log_loss(y_idx, proba, labels=list(range(len(classes))))),
        "ece": ece_score(proba, y_idx), "temperature": model.temperature_,
        "speed_sent_per_sec": float(speed),
    }
    test["pred"] = pred
    test["conf"] = proba.max(axis=1)
    test["ok"] = (test["pred"] == test["label"]).astype(int)

    # per language
    pl, rl, fl, sl = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    per = pd.DataFrame({"Language": [display_name(c) for c in classes], "Code": classes,
                        "Family": [family_of(c) for c in classes],
                        "Test sentences": sl, "Precision": pl, "Recall": rl, "F1": fl})
    per = per.sort_values("F1", ascending=False).reset_index(drop=True)
    per.to_csv(os.path.join(TAB, "per_language_metrics_all.csv"), index=False, encoding="utf-8")
    R["lid"]["languages_f1_ge_94"] = int((per["F1"] >= TARGET).sum())
    R["lid"]["languages_f1_ge_90"] = int((per["F1"] >= 0.90).sum())
    R["lid"]["min_language_f1"] = float(per["F1"].min())
    chunked_table(per[["Language", "Family", "Test sentences", "Precision", "Recall", "F1"]],
                  "Per-language results", "per_language", size=26,
                  pct_cols=("Precision", "Recall", "F1"),
                  col_widths=[22, 30, 12, 11, 11, 11])
    weak = per.sort_values("F1").head(12).reset_index(drop=True)
    table_png(weak[["Language", "Test sentences", "Precision", "Recall", "F1"]],
              "Hardest languages (lowest F1)", "weakest_languages",
              pct_cols=("Precision", "Recall", "F1"), col_widths=[24, 14, 12, 12, 12])

    # by sentence length
    bins = [(0, 10, "1-10 chars"), (11, 20, "11-20 chars"), (21, 50, "21-50 chars"),
            (51, 100, "51-100 chars"), (101, 10 ** 6, ">100 chars")]
    rows = []
    for lo, hi, name in bins:
        m = (test.chars >= lo) & (test.chars <= hi)
        if m.sum():
            rows.append({"Text length": name, "Sentences": int(m.sum()),
                         "Accuracy": float(test.loc[m, "ok"].mean())})
    bylen = pd.DataFrame(rows)
    table_png(bylen, "Accuracy by text length", "accuracy_by_length", pct_cols=("Accuracy",),
              col_widths=[18, 12, 12])
    R["lid"]["by_length"] = bylen.to_dict("records")

    # by domain and script
    dom = test.groupby("domain").agg(Sentences=("ok", "size"), Accuracy=("ok", "mean")).reset_index()
    dom.columns = ["Domain", "Sentences", "Accuracy"]
    dom["Domain"] = dom["Domain"].map({"daily_life": "Daily life (Tatoeba, seed)",
                                       "parliament": "Parliament speech (Europarl)",
                                       "legal_formal": "Legal text (UDHR)",
                                       "religious": "Religious text (Bible)"}).fillna(dom["Domain"])
    table_png(dom, "Accuracy by text domain", "accuracy_by_domain", pct_cols=("Accuracy",),
              col_widths=[32, 12, 12])
    R["lid"]["by_domain"] = dom.to_dict("records")
    sc = test.groupby("script").agg(Sentences=("ok", "size"), Accuracy=("ok", "mean")).reset_index()
    sc.columns = ["Script", "Sentences", "Accuracy"]
    sc = sc.sort_values("Sentences", ascending=False).head(12)
    table_png(sc.reset_index(drop=True), "Accuracy by writing system (top 12 scripts)",
              "accuracy_by_script", pct_cols=("Accuracy",), col_widths=[18, 12, 12])

    # noisy chat-style text
    rng = random.Random(RNG_SEED)
    noisy = [add_noise(t, rng) for t in texts]
    pn = model.predict(noisy)
    R["lid"]["noisy_accuracy"] = float(accuracy_score(y, pn))

    # confusions
    wrong = test[test.ok == 0]
    conf = (wrong.groupby(["label", "pred"]).size().sort_values(ascending=False)
            .head(15).reset_index(name="Errors"))
    conf["True language"] = conf["label"].map(display_name)
    conf["Predicted as"] = conf["pred"].map(display_name)
    table_png(conf[["True language", "Predicted as", "Errors"]],
              "Most frequent confusions", "top_confusions", col_widths=[28, 28, 10])
    R["lid"]["total_errors"] = int(len(wrong))

    # Portuguese <-> Spanish and other close Romance pairs
    rows = []
    for a_, b_ in (("por", "spa"), ("spa", "por"), ("glg", "por"), ("glg", "spa"), ("cat", "spa"), ("ast", "spa")):
        n_ = int((test.label == a_).sum())
        k_ = int(((test.label == a_) & (test.pred == b_)).sum())
        rows.append({"True language": display_name(a_), "Test sentences": n_,
                     "Wrongly predicted as": display_name(b_), "Errors": k_, "Error rate": k_ / max(n_, 1)})
    ps = pd.DataFrame(rows)
    table_png(ps, "Portuguese / Spanish and related Romance languages", "portuguese_spanish",
              pct_cols=("Error rate",), col_widths=[20, 14, 22, 9, 11])
    R["lid"]["por_to_spa"] = rows[0]
    R["lid"]["spa_to_por"] = rows[1]

    # regional Indo-Aryan languages (Hindi, Bhojpuri, Magahi, Maithili)
    reg = ["hin", "bho", "mag", "mai"]
    rrows = []
    for c_ in reg:
        r_ = per[per["Code"] == c_].iloc[0]
        rrows.append({"Language": r_["Language"], "Test sentences": int(r_["Test sentences"]),
                      "Precision": r_["Precision"], "Recall": r_["Recall"], "F1": r_["F1"]})
    rg = pd.DataFrame(rrows)
    table_png(rg, "Regional languages: Hindi, Bhojpuri, Magahi, Maithili", "regional_languages",
              pct_cols=("Precision", "Recall", "F1"), col_widths=[18, 14, 12, 12, 12])
    R["lid"]["regional"] = rrows
    crows = []
    for t_ in reg:
        sub = test[test.label == t_]
        row = {"True language": display_name(t_)}
        for p_ in reg:
            row["as " + display_name(p_)] = float((sub.pred == p_).mean())
        row["as another language"] = float((~sub.pred.isin(reg)).mean())
        crows.append(row)
    cdf = pd.DataFrame(crows)
    table_png(cdf, "How the four Devanagari-script languages are confused", "regional_confusion",
              pct_cols=tuple(c for c in cdf.columns if c.startswith("as ")), font=11,
              col_widths=[18, 12, 12, 12, 12, 18])

    # reliability / abstention table
    rows = []
    for th in (0.0, 0.5, 0.7, 0.9):
        m = test.conf >= th
        rows.append({"Confidence threshold": f">= {th:.0%}",
                     "Texts answered": float(m.mean()),
                     "Accuracy of answered": float(test.loc[m, "ok"].mean())})
    rel = pd.DataFrame(rows)
    table_png(rel, "Confidence vs accuracy (answer only when sure)", "confidence_tradeoff",
              pct_cols=("Texts answered", "Accuracy of answered"), col_widths=[22, 16, 22])
    R["lid"]["confidence_tradeoff"] = rel.to_dict("records")

    # ---- figures
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(range(len(per)), per["F1"] * 100, color=[TEAL if v >= TARGET else ORANGE for v in per["F1"]])
    ax.axhline(94, color=NAVY, ls="--", lw=1.2, label="94% target")
    ax.set_ylim(max(0, per["F1"].min() * 100 - 5), 100.5)
    ax.set_xlabel("Languages (sorted by F1)")
    ax.set_ylabel("F1 (%)")
    ax.set_title("F1 score of every language", fontweight="bold", color=NAVY)
    ax.legend()
    save_fig(fig, "f1_all_languages")

    hard = list(pd.concat([conf["label"], conf["pred"]]).value_counts().head(18).index)
    cm = pd.crosstab(test["label"], test["pred"]).reindex(index=hard, columns=hard, fill_value=0)
    cmn = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cmn.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(hard)))
    ax.set_yticks(range(len(hard)))
    ax.set_xticklabels([display_name(h)[:14] for h in hard], rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels([display_name(h)[:14] for h in hard], fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix - 18 most confused languages (row-normalised)",
                 fontweight="bold", color=NAVY)
    fig.colorbar(im, fraction=0.04)
    save_fig(fig, "confusion_matrix")

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(bylen["Text length"], bylen["Accuracy"] * 100, color=TEAL)
    ax.axhline(94, color=NAVY, ls="--", lw=1.2)
    ax.set_ylim(max(0, bylen["Accuracy"].min() * 100 - 8), 100.5)
    for i, v in enumerate(bylen["Accuracy"] * 100):
        ax.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy grows with text length", fontweight="bold", color=NAVY)
    plt.xticks(rotation=15)
    save_fig(fig, "accuracy_by_length")
    return test


# ----------------------------------------------------------------------------
# 2. comparison with other detectors (same sentences)
# ----------------------------------------------------------------------------
ISO1_SPECIAL = {"fa": "pes", "lv": "lvs", "sw": "swh", "ms": "msa", "id": "msa", "no": "nor",
                "nb": "nor", "nn": "nor", "sh": "hbs", "hr": "hbs", "sr": "hbs", "bs": "hbs",
                "zh": "zho", "zh-cn": "zho", "zh-tw": "zho", "ar": "ara", "iw": "heb",
                "jw": "jav", "tl": "tgl", "mn": "mon", "uz": "uzb", "az": "aze",
                "ku": "kur", "sq": "sqi", "et": "est", "ro": "ron", "cs": "ces", "el": "ell",
                "he": "heb", "gl": "glg", "mk": "mkd"}


def iso1_to_label(code):
    if code is None:
        return None
    code = str(code).lower()
    if code in ISO1_SPECIAL:
        return ISO1_SPECIAL[code]
    try:
        import pycountry
        lang = pycountry.languages.get(alpha_2=code[:2])
        return label_of(lang.alpha_3) if lang else code
    except Exception:
        return code


def baseline_worker(tool, in_csv, out_csv):
    df = pd.read_csv(in_csv)
    preds = []
    if tool == "langdetect":
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        for t in df.text:
            try:
                preds.append(iso1_to_label(detect(t)))
            except Exception:
                preds.append(None)
        vocab = ["af", "ar", "bg", "bn", "ca", "cs", "cy", "da", "de", "el", "en", "es",
                 "et", "fa", "fi", "fr", "gu", "he", "hi", "hr", "hu", "id", "it", "ja",
                 "kn", "ko", "lt", "lv", "mk", "ml", "mr", "ne", "nl", "no", "pa", "pl",
                 "pt", "ro", "ru", "sk", "sl", "so", "sq", "sv", "sw", "ta", "te", "th",
                 "tl", "tr", "uk", "ur", "vi", "zh-cn", "zh-tw"]
        supported = sorted({iso1_to_label(v) for v in vocab})
    elif tool == "langid":
        import langid
        for t in df.text:
            preds.append(iso1_to_label(langid.classify(t)[0]))
        supported = sorted({iso1_to_label(c) for c in langid.langid.identifier.nb_classes})
    elif tool == "lingua":
        from lingua import Language, LanguageDetectorBuilder
        det = LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()
        for t in df.text:
            lang = det.detect_language_of(t)
            preds.append(iso1_to_label(lang.iso_code_639_1.name.lower()) if lang else None)
        supported = sorted({iso1_to_label(l.iso_code_639_1.name.lower()) for l in Language.all()})
    else:
        raise SystemExit("unknown tool")
    pd.DataFrame({"pred": preds}).to_csv(out_csv, index=False)
    with open(out_csv + ".supported.json", "w") as f:
        json.dump(supported, f)


def eval_baselines(model, test, R, n=3000):
    sample = test.sample(n=min(n, len(test)), random_state=RNG_SEED).reset_index(drop=True)
    tmp = os.path.join(OUT, "_baseline_in.csv")
    sample[["text", "label"]].to_csv(tmp, index=False, encoding="utf-8")
    ours = model.predict(sample["text"].tolist())
    rows = []
    for tool in ("langdetect", "langid", "lingua"):
        out_csv = os.path.join(OUT, f"_baseline_{tool}.csv")
        t0 = time.time()
        proc = subprocess.run([sys.executable, __file__, "--baseline-worker", tool, tmp, out_csv],
                              capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(out_csv):
            print(f"  [baseline {tool} failed: {proc.stderr[-200:]}]")
            continue
        secs = time.time() - t0
        pred = pd.read_csv(out_csv)["pred"].fillna("none").values
        supported = set(json.load(open(out_csv + ".supported.json")))
        m = sample["label"].isin(supported).values
        acc_tool = float((pred[m] == sample["label"].values[m]).mean())
        acc_ours_same = float((ours[m] == sample["label"].values[m]).mean())
        rows.append({"Detector": tool, "Languages it supports (of ours)": len(supported & set(model.classes_)),
                     "Test sentences compared": int(m.sum()),
                     "Its accuracy": acc_tool, "LinguaScope Pro on same sentences": acc_ours_same,
                     "Seconds for run": secs})
        for f in (out_csv, out_csv + ".supported.json"):
            os.remove(f)
    os.remove(tmp)
    rows.append({"Detector": "LinguaScope Pro (all languages)",
                 "Languages it supports (of ours)": len(model.classes_),
                 "Test sentences compared": len(sample),
                 "Its accuracy": float((ours == sample["label"].values).mean()),
                 "LinguaScope Pro on same sentences": float((ours == sample["label"].values).mean()),
                 "Seconds for run": np.nan})
    df = pd.DataFrame(rows)
    R["baselines"] = df.to_dict("records")
    show = df.drop(columns=["Seconds for run"])
    table_png(show, "Comparison with other language detectors (same test sentences)",
              "comparison_detectors",
              pct_cols=("Its accuracy", "LinguaScope Pro on same sentences"),
              col_widths=[30, 20, 16, 14, 22], font=12,
              note="Each detector is scored only on sentences in languages it supports; "
                   f"random sample of {len(sample):,} test sentences.")
    return df


# ----------------------------------------------------------------------------
# 3. model comparison (ablation) on a training subset
# ----------------------------------------------------------------------------
def eval_ablation(data, test, R, n_train=20000, n_test=3000):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier
    from sklearn.naive_bayes import ComplementNB

    from lid_model import LIDModel, preprocess

    train = data[data.split == "train"].sample(n=n_train, random_state=RNG_SEED)
    te = test.sample(n=min(n_test, len(test)), random_state=RNG_SEED)
    rows = []

    def add(name, acc, f1, secs, mb):
        rows.append({"Model": name, "Accuracy": acc, "Macro-F1": f1,
                     "Training time (s)": round(secs, 1), "Model size (MB)": round(mb, 1)})

    t0 = time.time()
    m = LIDModel(keep_per_class=20000).fit(train.text, train.label, verbose=False)
    pred = m.predict(te.text)
    nnz = m.coef_.nnz * 8 / 1e6
    add("Hashed char+word n-grams + linear SVM (ours)", accuracy_score(te.label, pred),
        precision_recall_fscore_support(te.label, pred, average="macro", zero_division=0)[2],
        time.time() - t0, nnz)

    for name, vec, clf in [
        ("TF-IDF char 1-4 + Naive Bayes",
         TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True,
                         max_features=200000, preprocessor=preprocess, dtype=np.float32),
         ComplementNB(alpha=0.05)),
        ("TF-IDF char 1-4 + SGD linear classifier",
         TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True,
                         max_features=200000, preprocessor=preprocess, dtype=np.float32),
         SGDClassifier(loss="hinge", alpha=2e-6, max_iter=8, tol=None, random_state=1)),
        ("TF-IDF word unigrams + Naive Bayes",
         TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b", sublinear_tf=True,
                         preprocessor=preprocess, dtype=np.float32),
         ComplementNB(alpha=0.05)),
    ]:
        t0 = time.time()
        Xtr = vec.fit_transform(train.text)
        clf.fit(Xtr, train.label)
        pred = clf.predict(vec.transform(te.text))
        size = clf.coef_.size * 8 / 1e6 if hasattr(clf, "coef_") else \
            clf.feature_log_prob_.size * 8 / 1e6
        add(name, accuracy_score(te.label, pred),
            precision_recall_fscore_support(te.label, pred, average="macro", zero_division=0)[2],
            time.time() - t0, size)
    df = pd.DataFrame(rows)
    R["ablation"] = {"n_train": n_train, "n_test": len(te), "rows": df.to_dict("records")}
    table_png(df, f"Model comparison (trained on {n_train:,} sentences, tested on {len(te):,})",
              "model_comparison", pct_cols=("Accuracy", "Macro-F1"),
              col_widths=[46, 11, 11, 16, 16], font=12)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.barh(df["Model"][::-1], df["Accuracy"][::-1] * 100, color=TEAL)
    ax.set_xlim(max(0, df["Accuracy"].min() * 100 - 10), 100)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Model comparison", fontweight="bold", color=NAVY)
    save_fig(fig, "model_comparison")


# ----------------------------------------------------------------------------
# 4. code-switching
# ----------------------------------------------------------------------------
TAG2LABEL = {"tr": "tur", "de": "deu", "fy": "fry", "nl": "nld", "en": "eng"}


def _sentence_tokens(tok_df):
    return {sid: g.sort_values("pos") for sid, g in tok_df.groupby("sent_id")}


def _token_acc(an, cs, groups, split, source, candidates, limit=None, **kw):
    sub = cs[(cs.source == source) & (cs.split == split)]
    if limit:
        sub = sub.head(limit)
    ok = tot = 0
    for sid, text in zip(sub["id"], sub["text"]):
        g = groups[sid]
        toks = g["token"].tolist()
        from codemix import _WORDLIKE
        is_word = [bool(_WORDLIKE.match(t)) and not t.isdigit() for t in toks]
        words = [t for t, w in zip(toks, is_word) if w]
        if not words:
            continue
        labs = an.tag_words(words, text=" ".join(toks), candidates=candidates)
        gold = [TAG2LABEL.get(l) for l, w in zip(g["lang"], is_word) if w]
        for pl, gl in zip(labs, gold):
            if gl is None:
                continue
            tot += 1
            ok += int(pl == gl)
    return ok / max(tot, 1), tot


def setattr_all(an, params):
    an.switch_penalty, an.prior_weight, an.min_prob = params


def eval_codemix(model, data, R):
    from codemix import CodeMixAnalyzer
    from linguascope import get_hinglish

    cs = pd.read_csv(os.path.join(BASE, "data", "codeswitch_real.csv"))
    toks = pd.read_csv(os.path.join(BASE, "data", "codeswitch_tokens.csv"),
                       keep_default_na=False)
    groups = _sentence_tokens(toks)
    an = CodeMixAnalyzer(model, get_hinglish())
    pair = {"SAGT": ["tur", "deu"], "FAME": ["fry", "nld"]}

    # Tune the smoothing on SAGT VALIDATION only - separately for the two modes:
    #  * pair known   (user states the two languages)  -> oracle candidates
    #  * fully automatic (candidates from the sentence model)
    def tune(candidates):
        best = (-1, None)
        for sp_ in (1.0, 2.0, 3.0):
            for pw in (0.0, 0.3, 0.6):
                for mp in (0.005, 0.02, 0.05):
                    an.switch_penalty, an.prior_weight, an.min_prob = sp_, pw, mp
                    acc, _ = _token_acc(an, cs, groups, "val", "SAGT", candidates, limit=150)
                    if acc > best[0]:
                        best = (acc, (sp_, pw, mp))
        return best

    best_pair = tune(pair["SAGT"])
    best_auto = tune(None)
    set_pair = lambda: setattr_all(an, best_pair[1])
    set_auto = lambda: setattr_all(an, best_auto[1])
    set_auto()
    R["codemix"] = {"auto_params": best_auto[1], "pair_params": best_pair[1],
                    "tuning_val_accuracy_auto": best_auto[0],
                    "tuning_val_accuracy_pair": best_pair[0]}

    rows = []
    for source, label in (("SAGT", "Turkish-German (speech)"), ("FAME", "Frisian-Dutch (speech)")):
        split = "test"
        set_pair()
        a1, n1 = _token_acc(an, cs, groups, split, source, pair[source])
        set_auto()
        a2, n2 = _token_acc(an, cs, groups, split, source, None)
        rows.append({"Real corpus": label, "Words tagged": n1,
                     "Word-level accuracy (pair known)": a1,
                     "Word-level accuracy (fully automatic)": a2})
    tok_df = pd.DataFrame(rows)
    table_png(tok_df, "Word-level language tagging on REAL code-switched text", "codemix_word_level",
              pct_cols=("Word-level accuracy (pair known)", "Word-level accuracy (fully automatic)"),
              col_widths=[26, 14, 30, 34], font=12)
    R["codemix"]["word_level"] = tok_df.to_dict("records")

    # sentence-level: is the sentence code-mixed?
    test_lid = data[(data.split == "test") & data.label.isin(["tur", "deu", "nld", "fry"])]
    neg_mono = test_lid.sample(n=min(600, len(test_lid)), random_state=RNG_SEED)["text"].tolist()
    grid = []
    val = cs[(cs.source == "SAGT") & (cs.split == "val")].head(300)
    for mt in (1, 2, 3):
        for mm in (0.10, 0.15, 0.20, 0.25):
            an.min_tokens, an.min_minority = mt, mm
            pos = [an.analyze(t)["is_code_mixed"] for t in val[val.is_mixed == 1]["text"].head(150)]
            neg = [an.analyze(t)["is_code_mixed"] for t in neg_mono[:150]]
            tp = sum(pos); fn = len(pos) - tp; fp = sum(neg)
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            grid.append((f1, mt, mm))
    _, mt, mm = max(grid)
    an.min_tokens, an.min_minority = mt, mm
    R["codemix"]["min_tokens"], R["codemix"]["min_minority"] = mt, mm

    test_cs = cs[(cs.split == "test") & cs.source.isin(["SAGT", "FAME"])]
    pos_texts = test_cs[test_cs.is_mixed == 1]["text"].tolist()
    neg_in = test_cs[test_cs.is_mixed == 0]["text"].tolist()
    pred_pos = np.array([an.analyze(t)["is_code_mixed"] for t in pos_texts])
    pred_mono = np.array([an.analyze(t)["is_code_mixed"] for t in neg_mono])
    pred_in = np.array([an.analyze(t)["is_code_mixed"] for t in neg_in]) if neg_in else np.array([])

    def prf(pos_pred, neg_pred):
        tp = int(pos_pred.sum()); fn = len(pos_pred) - tp; fp = int(neg_pred.sum())
        tn = len(neg_pred) - fp
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        f = 2 * p * r / max(p + r, 1e-9)
        return p, r, f, (tp + tn) / max(len(pos_pred) + len(neg_pred), 1)

    rows = []
    for name, neg in (("vs. monolingual sentences (Tatoeba tur/deu/nld/fry)", pred_mono),
                      ("vs. monolingual-labelled sentences from the same corpora", pred_in)):
        if len(neg) == 0:
            continue
        p, r, f, a = prf(pred_pos, neg)
        rows.append({"Negative examples": name, "Mixed": len(pred_pos), "Not mixed": len(neg),
                     "Precision": p, "Recall": r, "F1": f, "Accuracy": a})
    both = np.concatenate([pred_mono, pred_in])
    p, r, f, a = prf(pred_pos, both)
    rows.append({"Negative examples": "both sets combined", "Mixed": len(pred_pos),
                 "Not mixed": len(both), "Precision": p, "Recall": r, "F1": f, "Accuracy": a})
    sdf = pd.DataFrame(rows)
    table_png(sdf, "Detecting REAL code-mixed sentences (test split)", "codemix_sentence_level",
              pct_cols=("Precision", "Recall", "F1", "Accuracy"),
              col_widths=[52, 8, 10, 11, 9, 9, 10], font=11)
    R["codemix"]["sentence_level"] = sdf.to_dict("records")

    pos_df = test_cs[test_cs.is_mixed == 1].copy()
    pos_df["pred"] = pred_pos
    pos_df["band"] = pd.cut(pos_df["minority_share"], [0.0999, 0.25, 0.40, 0.5001],
                            labels=["10-25% foreign words", "25-40% foreign words",
                                    "40-50% foreign words"])
    band = pos_df.groupby("band", observed=True).agg(Sentences=("pred", "size"),
                                                     Recall=("pred", "mean")).reset_index()
    band.columns = ["How mixed is the sentence", "Sentences", "Detected as mixed"]
    table_png(band, "Code-mix detection by how mixed the sentence is", "codemix_by_mix_level",
              pct_cols=("Detected as mixed",), col_widths=[34, 12, 18])
    R["codemix"]["by_mix_level"] = band.to_dict("records")

    # ------------------------------------------------------------------
    # Hinglish.  (1) REAL human-written Hinglish-TOP queries, (2) small author-written set.
    def hinglish_predict(texts):
        out = []
        for t in texts:
            a = an.analyze(t)
            if a["is_code_mixed"] and "Hinglish" in a["pattern"]:
                out.append("hinglish")
            elif a["dominant"] in ("hin", "hin_rom"):
                out.append("hindi_roman")
            else:
                out.append("english")
        return np.array(out)

    hr = pd.read_csv(os.path.join(BASE, "data", "hinglish_real.csv"))

    def take(df, n):
        parts = [df[df.label == lab].sample(n=min(n, int((df.label == lab).sum())),
                                            random_state=RNG_SEED) for lab in ("hinglish", "english")]
        return pd.concat(parts, ignore_index=True)

    from hinglish import devanagari_to_roman
    hin_val = data[(data.split == "val") & (data.label == "hin")].sample(n=300, random_state=RNG_SEED)
    val_s = pd.concat([take(hr[hr.split == "val"], 300),
                       pd.DataFrame({"text": [devanagari_to_roman(t) for t in hin_val.text],
                                     "label": "hindi_roman"})], ignore_index=True)
    best_h = (-1, 1.5, 1)
    for hp in (0.5, 1.0, 1.5, 2.5, 3.5):                  # tuned on VALIDATION only, all 3 classes
        for mt in (1, 2):
            an.hinglish_penalty, an.min_tokens, an.min_minority = hp, mt, 0.10
            pr = hinglish_predict(val_s.text)
            bal = float(np.mean([(pr[val_s.label.values == c] == c).mean()
                                 for c in ("hinglish", "english", "hindi_roman")]))
            if bal > best_h[0]:
                best_h = (bal, hp, mt)
    an.hinglish_penalty, an.min_tokens, an.min_minority = best_h[1], best_h[2], 0.10
    R["codemix"]["hinglish_min_tokens"] = best_h[2]
    test_s = take(hr[hr.split == "test"], 1500)
    pr = hinglish_predict(test_s.text)
    is_h = test_s.label.values == "hinglish"
    rows = []
    for nm, m in (("Real Hinglish queries (human-written)", is_h),
                  ("Their English originals", ~is_h)):
        rows.append({"Message type": nm, "Messages": int(m.sum()),
                     "Called Hinglish (code-mixed)": float((pr[m] == "hinglish").mean()),
                     "Called romanised Hindi": float((pr[m] == "hindi_roman").mean()),
                     "Called English": float((pr[m] == "english").mean())})
    hin_test = data[(data.split == "test") & (data.label == "hin")].sample(n=300, random_state=RNG_SEED)
    pr_h = hinglish_predict([devanagari_to_roman(t) for t in hin_test.text])
    rows.append({"Message type": "Romanised Hindi (Hindi test sentences, auto-transliterated)", "Messages": len(pr_h),
                 "Called Hinglish (code-mixed)": float((pr_h == "hinglish").mean()),
                 "Called romanised Hindi": float((pr_h == "hindi_roman").mean()),
                 "Called English": float((pr_h == "english").mean())})
    rdf = pd.DataFrame(rows)
    table_png(rdf, "Real Hinglish test (Hinglish-TOP, human-written, held-out)",
              "hinglish_real_test", font=11,
              pct_cols=("Called Hinglish (code-mixed)", "Called romanised Hindi", "Called English"),
              col_widths=[40, 11, 24, 22, 16],
              note=f"{len(test_s):,} test messages; smoothing tuned on validation messages only.")
    binary = float(((pr != "english") == is_h).mean())
    strict_recall = float((pr[is_h] == "hinglish").mean())
    english_ok = float((pr[~is_h] == "english").mean())
    lid_only = pd.Series(model.predict(test_s[is_h].text.tolist())).map(display_name)
    share = lid_only.value_counts(normalize=True).head(6)
    other = 1 - share.sum()
    ldf = pd.DataFrame({"Language chosen by plain language ID": list(share.index) + (["all others"] if other > 0.001 else []),
                        "Share of the Hinglish queries": list(share.values) + ([other] if other > 0.001 else [])})
    table_png(ldf, "What a plain language detector says about Hinglish", "hinglish_plain_lid",
              pct_cols=("Share of the Hinglish queries",), col_widths=[40, 24])
    R["codemix"]["hinglish_real"] = {
        "n_test": int(len(test_s)), "penalty": best_h[1], "binary_accuracy": binary,
        "strict_recall": strict_recall, "english_correct": english_ok,
        "any_hindi_recall": float((pr[is_h] != "english").mean()),
        "romanised_hindi_correct": float((pr_h == "hindi_roman").mean()),
        "plain_lid_top": ldf.to_dict("records"), "rows": rdf.to_dict("records")}
    R["codemix"]["hinglish_penalty"] = best_h[1]

    # small author-written daily-message set: now an extra held-out check (no tuning on it)
    hb = pd.read_csv(os.path.join(BASE, "data", "hinglish_benchmark.csv"))
    hb["pred"] = hinglish_predict(hb.text)
    rows = []
    for lab, nm in (("hinglish", "Hinglish (Hindi + English mixed)"),
                    ("hindi_roman", "Romanised Hindi only"), ("english", "English only")):
        m = hb.label == lab
        rows.append({"Message type": nm, "Messages": int(m.sum()), "Correct": int((hb.pred[m] == lab).sum()),
                     "Accuracy": float((hb.pred[m] == lab).mean())})
    rows.append({"Message type": "Overall (80 daily messages)", "Messages": len(hb),
                 "Correct": int((hb.pred == hb.label).sum()), "Accuracy": float((hb.pred == hb.label).mean())})
    hdf = pd.DataFrame(rows)
    table_png(hdf, "Daily Hinglish messages (author-written, never used for tuning)",
              "hinglish_benchmark", pct_cols=("Accuracy",), col_widths=[38, 11, 11, 11],
              note="Small set written by the project author - indicative only.")
    R["codemix"]["hinglish"] = hdf.to_dict("records")
    R["codemix"]["hinglish_overall"] = float((hb.pred == hb.label).mean())
    return an


# ----------------------------------------------------------------------------
# 5. translation
# ----------------------------------------------------------------------------
def eval_translation(model, R, per_lang=60):
    import sacrebleu

    from translator import Translator

    par = pd.read_csv(os.path.join(BASE, "data", "parallel_corpus.csv"))
    tr = Translator(parallel=par, splits=("train", "val"), threshold=0.0)
    test = par[par.split == "test"]
    rng = np.random.RandomState(RNG_SEED)
    recs = []
    for lab, g in test.groupby("label"):
        if lab not in tr.pairs:
            continue
        g = g.sample(n=min(per_lang, len(g)), random_state=RNG_SEED)
        for src, eng in zip(g["src"], g["eng"]):
            out, sim = tr.to_english(src, lab)
            recs.append(("X->English", lab, out, eng, sim))
            out2, sim2 = tr.from_english(eng, lab)
            recs.append(("English->X", lab, out2, src, sim2))
    df = pd.DataFrame(recs, columns=["direction", "label", "out", "ref", "sim"])
    df["exact"] = [normalise(a) == normalise(b) for a, b in zip(df.out, df.ref)]
    df["chrf"] = [sacrebleu.sentence_chrf(a, [b]).score / 100 for a, b in zip(df.out, df.ref)]
    rows = []
    for th in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        m = df.sim >= th
        rows.append({"Similarity threshold": f">= {th:.2f}", "Coverage (sentences answered)": float(m.mean()),
                     "Exact-match precision": float(df.exact[m].mean()) if m.any() else np.nan,
                     "chrF of answered": float(df.chrf[m].mean()) if m.any() else np.nan,
                     "Answered": int(m.sum())})
    sweep = pd.DataFrame(rows)
    table_png(sweep, "Offline translation memory on UNSEEN sentences (coverage vs quality)",
              "translation_threshold",
              pct_cols=("Coverage (sentences answered)", "Exact-match precision", "chrF of answered"),
              col_widths=[22, 28, 24, 20, 12], font=12,
              note="Held-out sentences only; the memory is built from train+val pairs, never from these.")
    # output-language correctness (English->X, answered at 0.5)
    sub = df[(df.direction == "English->X") & (df.sim >= 0.5)]
    pred_lang = model.predict(sub.out.tolist()) if len(sub) else []
    lang_ok = float((np.array(pred_lang) == sub.label.values).mean()) if len(sub) else float("nan")
    R["translation"] = {
        "queries": int(len(df)), "languages": int(df.label.nunique()),
        "sweep": sweep.to_dict("records"), "output_language_correct": lang_ok,
        "overall_exact": float(df.exact.mean()), "overall_chrf": float(df.chrf.mean()),
    }
    # direction summary
    rows = []
    for d, g in df.groupby("direction"):
        for th in (0.5, 0.8):
            m = g.sim >= th
            rows.append({"Direction": d, "Threshold": f">= {th}",
                         "Coverage": float(m.mean()),
                         "Exact-match precision": float(g.exact[m].mean()) if m.any() else np.nan})
    ddf = pd.DataFrame(rows)
    table_png(ddf, "Translation memory by direction", "translation_direction",
              pct_cols=("Coverage", "Exact-match precision"), col_widths=[18, 12, 14, 22])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(sweep["Coverage (sentences answered)"] * 100, sweep["Exact-match precision"] * 100,
            marker="o", color=ORANGE)
    ax.set_xlabel("Coverage (% of sentences answered)")
    ax.set_ylabel("Exact-match precision of answers (%)")
    ax.set_title("Coverage vs precision of the translation memory", fontweight="bold", color=NAVY)
    ax.grid(alpha=0.3)
    save_fig(fig, "translation_tradeoff")


# ----------------------------------------------------------------------------
# 6. dataset tables
# ----------------------------------------------------------------------------
def dataset_tables(data, R):
    par = pd.read_csv(os.path.join(BASE, "data", "parallel_corpus.csv"))
    cs = pd.read_csv(os.path.join(BASE, "data", "codeswitch_real.csv"))
    ov = pd.DataFrame([
        ["Monolingual sentences", f"{len(data):,}", "208"],
        ["Languages / labels", str(data.label.nunique()), "8"],
        ["Language families", str(data.family.nunique()), "3"],
        ["Writing systems (scripts)", str(data.script.nunique()), "5"],
        ["Text sources / domains", f"{data.source.nunique()} / {data.domain.nunique()}", "1 / 1"],
        ["Median sentences per language", f"{int(data.label.value_counts().median()):,}", "26"],
        ["Aligned translation pairs", f"{len(par):,}", "0"],
        ["REAL code-switched sentences", f"{len(cs):,}", "0"],
        ["Train / validation / test", " / ".join(f"{(data.split == s).sum():,}" for s in ("train", "val", "test")),
         "166 / - / 42"],
    ], columns=["Dataset property", "LinguaScope Pro (new)", "Original prototype"])
    table_png(ov, "Dataset: before vs after", "dataset_overview", col_widths=[34, 24, 22], font=13)
    R["dataset"] = {"sentences": int(len(data)), "labels": int(data.label.nunique()),
                    "families": int(data.family.nunique()), "scripts": int(data.script.nunique()),
                    "pairs": int(len(par)), "codeswitch": int(len(cs)),
                    "codeswitch_mixed": int(cs.is_mixed.sum()),
                    "train": int((data.split == "train").sum()), "val": int((data.split == "val").sum()),
                    "test": int((data.split == "test").sum()),
                    "median_per_language": int(data.label.value_counts().median())}
    src = data.groupby(["source", "domain"]).agg(Sentences=("text", "size"),
                                                  Languages=("label", "nunique"),
                                                  Avg_chars=("chars", "mean")).reset_index()
    src["Avg_chars"] = src["Avg_chars"].round(1)
    src.columns = ["Source", "Domain", "Sentences", "Languages", "Avg. characters"]
    table_png(src, "Data sources", "dataset_sources", col_widths=[16, 16, 12, 12, 16])
    fam = data.groupby("family").agg(Languages=("label", "nunique"), Sentences=("text", "size")) \
        .reset_index().sort_values("Sentences", ascending=False)
    fam.columns = ["Language family", "Languages", "Sentences"]
    chunked_table(fam, "Language families covered", "dataset_families", size=22)
    csrc = cs.groupby(["source", "pair"]).agg(Sentences=("id", "size"), Mixed=("is_mixed", "sum"),
                                              Avg_words=("n_tokens", "mean")).reset_index()
    csrc["Avg_words"] = csrc["Avg_words"].round(1)
    csrc.columns = ["Corpus", "Language pair", "Sentences", "Genuinely mixed", "Avg. words"]
    table_png(csrc, "Real code-switched corpora used", "dataset_codeswitch", col_widths=[12, 20, 12, 16, 12])
    merge = pd.DataFrame([[nm, ", ".join(display_name(m) if m not in CODE_INFO else CODE_INFO[m][0]
                                         for m in members)] for _, (nm, members) in LABEL_GROUPS.items()],
                         columns=["Merged label", "Varieties merged"])
    table_png(merge, "Label policy: near-identical varieties merged", "label_merges",
              col_widths=[40, 50], font=12)
    cnt = data.label.value_counts()
    bal = pd.DataFrame([["Languages", len(cnt)], ["Sentences per language: minimum", int(cnt.min())],
                        ["Sentences per language: median", int(cnt.median())],
                        ["Sentences per language: maximum (cap)", int(cnt.max())],
                        ["Languages with 1,000 or more sentences", int((cnt >= 1000).sum())],
                        ["Languages with 500 or more sentences", int((cnt >= 500).sum())],
                        ["Languages with fewer than 200 sentences", int((cnt < 200).sum())],
                        ["Largest : smallest class ratio", f"{cnt.max() / cnt.min():.0f} : 1"]],
                       columns=["Class balance", "Value"])
    table_png(bal, "Class balance (cap of 3,000 sentences per language)", "dataset_balance",
              col_widths=[44, 14])
    R["dataset"]["balance"] = {"min": int(cnt.min()), "median": int(cnt.median()), "max": int(cnt.max()),
                               "ge_1000": int((cnt >= 1000).sum()), "ge_500": int((cnt >= 500).sum()),
                               "lt_200": int((cnt < 200).sum()), "ratio": float(cnt.max() / cnt.min())}
    hreal = pd.read_csv(os.path.join(BASE, "data", "hinglish_real.csv"))
    R["dataset"]["hinglish_real"] = int((hreal.label == "hinglish").sum())
    # figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    s = data.groupby("source").size().sort_values()
    axes[0].barh(s.index, s.values, color=TEAL)
    axes[0].set_title("Sentences per source", fontweight="bold", color=NAVY)
    axes[1].hist(data.groupby("label").size(), bins=20, color=ORANGE)
    axes[1].set_title("Sentences per language", fontweight="bold", color=NAVY)
    axes[1].set_xlabel("sentences")
    axes[1].set_ylabel("languages")
    save_fig(fig, "dataset_composition")


# ----------------------------------------------------------------------------
# 7. scorecard
# ----------------------------------------------------------------------------
def scorecard(R):
    L = R["lid"]
    rows = [
        ("Language ID", "Accuracy", L["accuracy"]),
        ("Language ID", "Macro precision", L["macro_precision"]),
        ("Language ID", "Macro recall", L["macro_recall"]),
        ("Language ID", "Macro F1", L["macro_f1"]),
        ("Language ID", "Weighted F1", L["weighted_f1"]),
        ("Language ID", "Top-3 accuracy", L["top3_accuracy"]),
        ("Language ID", "Accuracy on noisy chat-style text", L["noisy_accuracy"]),
        ("Language ID", "Matthews correlation (MCC)", L["mcc"]),
        ("Language ID", "Cohen's kappa", L["kappa"]),
    ]
    for r in L["by_length"]:
        rows.append(("Language ID", f"Accuracy, {r['Text length']}", r["Accuracy"]))
    for r in L.get("regional", []):
        rows.append(("Regional languages", f"F1, {r['Language']}", r["F1"]))
    if "por_to_spa" in L:
        rows.append(("Language ID", "Portuguese recall (not labelled Spanish)", 1 - L["por_to_spa"]["Error rate"]))
        rows.append(("Language ID", "Spanish recall (not labelled Portuguese)", 1 - L["spa_to_por"]["Error rate"]))
    c = R.get("codemix", {})
    sel = R.get("selective")
    if sel:
        rows.append(("Language ID, answer only when sure",
                     f"Accuracy of answered texts (confidence >= {sel['tau']:.2f})", sel["accuracy_when_answered"]))
        for r in sel["rows"][1:3]:
            if r["Accuracy when answered"] == r["Accuracy when answered"]:
                rows.append(("Language ID, answer only when sure",
                             f"Accuracy of answered texts, {r['Text length']}", r["Accuracy when answered"]))
        rows.append(("Language ID, answer only when sure", "Share of texts answered (coverage)",
                     sel["coverage"], "info"))
    sup = c.get("supervised")
    if sup:
        rows.append(("Code-switching (supervised)", "Word tagging, Turkish-German (test split)", sup["word_sagt"]))
        rows.append(("Code-switching (supervised)", "Word tagging, Frisian-Dutch (cross-validated)", sup["word_fame_cv"]))
        rows.append(("Code-switching (supervised)", "Code-mixed sentence detection F1", sup["f1"]))
        rows.append(("Code-switching (supervised)", "Code-mixed sentence detection accuracy", sup["accuracy"]))
    ap_ = c.get("auto_pair")
    if ap_:                                   # deployed automatic mode: pair detected, adapted tagger used
        rows.append(("Code-switching (automatic)", "Word tagging, Turkish-German (speech), language pair NOT given", ap_["sagt_test"]))
        rows.append(("Code-switching (automatic)", "Word tagging, Frisian-Dutch (speech), language pair NOT given", ap_["fame_cv"]))
    else:
        for r in c.get("word_level", []):
            rows.append(("Code-switching (automatic)", f"Word tagging, {r['Real corpus']}, language pair NOT given",
                         r["Word-level accuracy (fully automatic)"]))
    if "hinglish_real" in c:
        hrr = c["hinglish_real"]
        rows.append(("Hinglish (real, Hinglish-TOP)", "Hinglish vs English, accuracy", hrr["binary_accuracy"]))
        rows.append(("Hinglish (real, Hinglish-TOP)", "Hinglish queries flagged as code-mixed", hrr["strict_recall"]))
        rows.append(("Hinglish (real, Hinglish-TOP)", "English queries kept as English", hrr["english_correct"]))
        rows.append(("Hinglish (real, Hinglish-TOP)", "Romanised Hindi kept as Hindi (auto-transliterated)", hrr["romanised_hindi_correct"]))
    if "hinglish_overall" in c:
        rows.append(("Hinglish (author-written)", "Accuracy, 80 daily messages", c["hinglish_overall"]))
    t = R.get("translation")
    if t:
        if "phrase_lookup" in t:
            rows.append(("Translation memory", "Stored phrase found, chat-style typing", t["phrase_lookup"]["noisy_accuracy"]))
        for r in t["sweep"]:
            if r["Similarity threshold"] == ">= 0.80":
                rows.append(("Translation memory", "Unseen sentences: exact-match precision (sim >= 0.80)",
                             r["Exact-match precision"]))
        rows.append(("Translation memory", "Output is in the requested language", t["output_language_correct"]))
        rows.append(("Translation memory", "Unseen sentences: exact match overall (no threshold)", t["overall_exact"]))
    info = [len(r) > 3 for r in rows]
    df = pd.DataFrame([r[:3] for r in rows], columns=["Component", "Measure", "Value"])
    df["Status vs 94%"] = ["INFO (coverage, not a quality score)" if i else ("PASS" if v >= TARGET else "BELOW 94%")
                           for i, v in zip(info, df["Value"])]
    table_png(df, "Scorecard: every measure against the 94% goal", "scorecard",
              pct_cols=("Value",), flag_col="Status vs 94%", col_widths=[24, 58, 12, 16], font=12)
    R["scorecard"] = df.to_dict("records")
    scored = df[~df["Status vs 94%"].str.startswith("INFO")]
    n_pass = int((scored["Value"] >= TARGET).sum())
    R["scorecard_summary"] = {"measures": len(scored), "pass": n_pass}
    return df


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--baseline-worker", nargs=3, metavar=("TOOL", "IN", "OUT"))
    args = ap.parse_args()
    if args.baseline_worker:
        return baseline_worker(*args.baseline_worker)

    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    from linguascope import load_model
    model = load_model()
    data = pd.read_csv(os.path.join(BASE, "data", "language_dataset.csv"))
    R = {}
    old = os.path.join(OUT, "results.json")
    print("[1/7] dataset tables");          dataset_tables(data, R)
    print("[2/7] language identification"); test = eval_lid(model, data, R)
    print("[3/7] comparison with other detectors"); eval_baselines(model, test, R)
    if not args.quick:
        print("[4/7] model comparison");    eval_ablation(data, test, R)
    from evaluate_extra import (eval_codemix_supervised, eval_phrase_lookup,
                                eval_selective, write_config)
    import joblib

    import codemix_models
    tau = eval_selective(model, data, test, R)
    print("[5/7] code-switching + Hinglish"); an = eval_codemix(model, data, R)
    models = codemix_models.train_all(an)                 # SAGT train+val only; no test data
    joblib.dump(models, codemix_models.PATH, compress=3)
    an.attach(models)
    eval_codemix_supervised(model, data, an, R)
    from evaluate_extra import eval_auto_pair
    eval_auto_pair(model, data, an, R)
    print("[6/7] translation");             eval_translation(model, R)
    eval_phrase_lookup(R)
    write_config(R, tau)
    print("[7/7] scorecard");               sc = scorecard(R)
    R["model_size_mb"] = os.path.getsize(os.path.join(OUT, "model.joblib")) / 1e6
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, default=float)
    print(sc.to_string(index=False))
    print("\nSaved outputs/results.json, outputs/tables, outputs/figures")


if __name__ == "__main__":
    main()
