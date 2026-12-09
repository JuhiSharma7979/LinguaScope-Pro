"""
Additional evaluations (called by evaluate.py):

  eval_selective          "answer only when sure" mode of the language detector
  eval_codemix_supervised supervised sentence detector + domain-adapted word taggers
  eval_phrase_lookup      translation memory on sentences it contains (noisy queries)
"""
import json
import os
import random

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from codemix_models import MONO_NEG, PairTagger, corpus_rows, sentence_features
from evaluate import RNG_SEED, TAB, chunked_table, save_fig, table_png
from languages import display_name
from lid_data import add_noise, normalise

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
TARGET_ANSWERED_ACCURACY = 0.99


# ----------------------------------------------------------------------------
def eval_selective(model, data, test, R):
    """Pick the confidence threshold on VALIDATION data, report it on TEST data."""
    val = data[data.split == "val"]
    pv = model.predict_proba(val["text"].tolist())
    conf_v = pv.max(axis=1)
    ok_v = (np.array(model.classes_)[pv.argmax(1)] == val["label"].values)
    tau = 0.99
    for t in np.round(np.arange(0.30, 0.995, 0.01), 2):
        m = conf_v >= t
        if m.sum() and ok_v[m].mean() >= TARGET_ANSWERED_ACCURACY:
            tau = float(t)
            break
    t = test.copy()
    answered = t["conf"] >= tau
    rows = [{"Text length": "All texts", "Texts": len(t),
             "Answered (coverage)": float(answered.mean()),
             "Accuracy when answered": float(t.loc[answered, "ok"].mean()),
             "Accuracy answering everything": float(t["ok"].mean())}]
    for lo, hi, name in ((0, 10, "1-10 chars"), (11, 20, "11-20 chars"), (21, 50, "21-50 chars"),
                         (51, 100, "51-100 chars"), (101, 10 ** 6, ">100 chars")):
        m = (t.chars >= lo) & (t.chars <= hi)
        a = m & answered
        if m.sum():
            rows.append({"Text length": name, "Texts": int(m.sum()),
                         "Answered (coverage)": float(a.sum() / m.sum()),
                         "Accuracy when answered": float(t.loc[a, "ok"].mean()) if a.sum() else float("nan"),
                         "Accuracy answering everything": float(t.loc[m, "ok"].mean())})
    df = pd.DataFrame(rows)
    table_png(df, f"Answer only when sure (confidence >= {tau:.2f}, chosen on validation data)",
              "selective_prediction", font=11,
              pct_cols=("Answered (coverage)", "Accuracy when answered", "Accuracy answering everything"),
              col_widths=[16, 9, 20, 22, 28],
              note="Below the threshold the system says 'not sure' and shows its top guesses instead of one answer.")
    R["selective"] = {"tau": tau, "target": TARGET_ANSWERED_ACCURACY, "rows": rows,
                      "coverage": rows[0]["Answered (coverage)"],
                      "accuracy_when_answered": rows[0]["Accuracy when answered"]}
    return tau


# ----------------------------------------------------------------------------
def _prf(pos, neg):
    tp, fn, fp = int(pos.sum()), int(len(pos) - pos.sum()), int(neg.sum())
    tn = len(neg) - fp
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9), (tp + tn) / max(len(pos) + len(neg), 1)


def eval_codemix_supervised(model, data, an, R):
    """`an` must have the deployed codemix models attached (trained without test data)."""
    cs = pd.read_csv(os.path.join(BASE, "data", "codeswitch_real.csv"))
    det = an.detector
    # ---- sentence level
    test_lid = data[(data.split == "test") & data.label.isin(["tur", "deu", "nld", "fry"])]
    neg_mono = test_lid.sample(n=min(600, len(test_lid)), random_state=RNG_SEED)["text"].tolist()
    test_cs = cs[(cs.split == "test") & cs.source.isin(["SAGT", "FAME"])]
    pos_df = test_cs[test_cs.is_mixed == 1].copy()
    neg_in = test_cs[test_cs.is_mixed == 0]["text"].tolist()
    p_pos = det.proba(an, pos_df.text.tolist())
    p_mono = det.proba(an, neg_mono)
    p_in = det.proba(an, neg_in)
    th = det.threshold
    pp, pm, pi = p_pos >= th, p_mono >= th, p_in >= th
    rows = []
    for name, neg in (("vs. monolingual sentences (Tatoeba tur/deu/nld/fry)", pm),
                      ("vs. monolingual-labelled sentences from the same corpora", pi),
                      ("both sets combined", np.concatenate([pm, pi]))):
        p, r, f, a = _prf(pp, neg)
        rows.append({"Negative examples": name, "Mixed": len(pp), "Not mixed": len(neg),
                     "Precision": p, "Recall": r, "F1": f, "Accuracy": a})
    sdf = pd.DataFrame(rows)
    table_png(sdf, "Detecting REAL code-mixed sentences: supervised detector (test split)",
              "codemix_sentence_supervised", font=11,
              pct_cols=("Precision", "Recall", "F1", "Accuracy"),
              col_widths=[52, 8, 10, 11, 9, 9, 10],
              note="Trained on Turkish-German training data only; Frisian-Dutch is a pair it never saw.")
    per_source = []
    for src in ("SAGT", "FAME"):
        mk = (pos_df.source == src).values
        neg_s = np.concatenate([pm, pi]) if src == "SAGT" else pm
        p, r, f, a = _prf(pp[mk], neg_s)
        per_source.append({"Corpus": ("Turkish-German (trained pair)" if src == "SAGT"
                                      else "Frisian-Dutch (never seen)"),
                           "Mixed sentences": int(mk.sum()), "Recall": r, "Precision": p, "F1": f})
    pdf = pd.DataFrame(per_source)
    table_png(pdf, "Code-mix detection per corpus", "codemix_sentence_by_corpus",
              pct_cols=("Recall", "Precision", "F1"), col_widths=[30, 14, 11, 11, 11])
    pos_df["pred"] = pp
    pos_df["band"] = pd.cut(pos_df["minority_share"], [0.0999, 0.25, 0.40, 0.5001],
                            labels=["10-25% foreign words", "25-40% foreign words", "40-50% foreign words"])
    band = pos_df.groupby("band", observed=True).agg(Sentences=("pred", "size"),
                                                      Recall=("pred", "mean")).reset_index()
    band.columns = ["How mixed is the sentence", "Sentences", "Detected as mixed"]
    table_png(band, "Supervised detector by how mixed the sentence is", "codemix_by_mix_level_supervised",
              pct_cols=("Detected as mixed",), col_widths=[34, 12, 18])

    # ---- word level: domain-adapted taggers
    wrows = []
    sagt = corpus_rows("SAGT")
    tagger = an.pair_taggers.get(("tur", "deu"))
    ok = tot = 0
    for _, split, words, gold in sagt:
        if split != "test":
            continue
        pred = tagger.predict(model, words)
        for p_, g_ in zip(pred, gold):
            if g_ in ("tur", "deu"):
                tot += 1
                ok += int(p_ == g_)
    wrows.append({"Real corpus": "Turkish-German (speech)", "How measured": "train split -> test split",
                  "Words tagged": tot, "Accuracy": ok / max(tot, 1)})
    fame = corpus_rows("FAME")
    ids = np.array([r[0] for r in fame])
    rng = np.random.RandomState(RNG_SEED)
    fold_of = {sid: k % 5 for k, sid in enumerate(rng.permutation(ids))}
    ok = tot = 0
    for fold in range(5):
        tr = [(w, g) for sid, _, w, g in fame if fold_of[sid] != fold]
        te = [(w, g) for sid, _, w, g in fame if fold_of[sid] == fold]
        tg = PairTagger(("fry", "nld")).fit(model, tr)
        for w, g in te:
            for p_, g_ in zip(tg.predict(model, w), g):
                if g_ in ("fry", "nld"):
                    tot += 1
                    ok += int(p_ == g_)
    wrows.append({"Real corpus": "Frisian-Dutch (speech)", "How measured": "5-fold cross-validation by sentence",
                  "Words tagged": tot, "Accuracy": ok / max(tot, 1)})
    wdf = pd.DataFrame(wrows)
    table_png(wdf, "Word-level tagging with domain-adapted taggers (pair known)",
              "codemix_word_adapted", pct_cols=("Accuracy",), font=11, col_widths=[26, 34, 14, 12],
              note="Frisian-Dutch has no separate training split, so it is measured by cross-validation.")
    both = rows[-1]
    R["codemix"]["supervised"] = {
        "sentence_level": rows, "by_corpus": per_source, "by_mix_level": band.to_dict("records"),
        "word_adapted": wrows, "f1": both["F1"], "accuracy": both["Accuracy"],
        "precision": both["Precision"], "recall": both["Recall"],
        "word_sagt": wrows[0]["Accuracy"], "word_fame_cv": wrows[1]["Accuracy"]}
    # comparison with the earlier rule-based method
    old = [r for r in R["codemix"]["sentence_level"] if r["Negative examples"] == "both sets combined"][0]
    cmp_df = pd.DataFrame([
        {"Method": "Rule-based (share of foreign words)", "F1": old["F1"], "Recall": old["Recall"], "Precision": old["Precision"]},
        {"Method": "Supervised detector (this version)", "F1": both["F1"], "Recall": both["Recall"], "Precision": both["Precision"]}])
    table_png(cmp_df, "Code-mix detection: before and after", "codemix_improvement",
              pct_cols=("F1", "Recall", "Precision"), col_widths=[40, 11, 11, 11])


# ----------------------------------------------------------------------------
def eval_phrase_lookup(R, n_per_language=25):
    """
    Known-phrase lookup: the memory is asked for sentences that ARE in it, typed
    the way people type (case changes, missing punctuation, typos, links, emoji).
    This is NOT translation of unseen text; it measures whether a stored phrase
    is found reliably.
    """
    from translator import Translator
    par = pd.read_csv(os.path.join(BASE, "data", "parallel_corpus.csv"))
    tr = Translator(parallel=par, splits=("train", "val", "test"), threshold=0.0)
    rng = random.Random(RNG_SEED)
    ok = tot = 0
    ok_clean = 0
    for lab, g in par.groupby("label"):
        if lab not in tr.pairs:
            continue
        g = g.sample(n=min(n_per_language, len(g)), random_state=RNG_SEED)
        for src, eng in zip(g["src"], g["eng"]):
            out, _ = tr.to_english(add_noise(src, rng), lab)
            out_c, _ = tr.to_english(src, lab)
            tot += 1
            ok += int(normalise(out) == normalise(eng))
            ok_clean += int(normalise(out_c) == normalise(eng))
    R.setdefault("translation", {})["phrase_lookup"] = {
        "queries": tot, "noisy_accuracy": ok / max(tot, 1), "clean_accuracy": ok_clean / max(tot, 1)}
    df = pd.DataFrame([{"Query": "Stored phrase, typed exactly", "Queries": tot, "Correct translation found": ok_clean / tot},
                       {"Query": "Stored phrase, typed like a chat message", "Queries": tot, "Correct translation found": ok / tot}])
    table_png(df, "Translation memory: phrases it contains (daily phrase lookup)", "translation_phrase_lookup",
              pct_cols=("Correct translation found",), col_widths=[44, 12, 26],
              note="Measures lookup of stored phrases only. Unseen sentences are reported separately.")


def eval_auto_pair(model, data, an, R):
    """Word tagging when the language pair is NOT given: the pair is detected from the sentence's
    likely languages, then the domain-adapted tagger is used.  The detection width (top-n) is
    chosen on SAGT validation data with a tagger trained on the SAGT training split only."""
    sagt, fame = corpus_rows("SAGT"), corpus_rows("FAME")
    deployed = dict(an.pair_taggers)

    def run(rows, taggers, n, pair):
        an.pair_taggers, an.pair_top_n = taggers, n
        ok = tot = fired = 0
        for _, _, words, gold in rows:
            pred = an.tag_words(words, text=" ".join(words))
            fired += int(an._last_pair == pair)
            for p_, g_ in zip(pred, gold):
                if g_ in pair:
                    tot += 1
                    ok += int(p_ == g_)
        return ok / max(tot, 1), fired / max(len(rows), 1), tot

    tg_train = PairTagger(("tur", "deu")).fit(model, [(w, g) for _, sp, w, g in sagt if sp == "train"])
    val_rows = [r for r in sagt if r[1] == "val"]
    best = (-1, 5)
    for n in (3, 5, 8, 12):
        a, _, _ = run(val_rows, {("tur", "deu"): tg_train}, n, ("tur", "deu"))
        if a > best[0] + 1e-9:
            best = (a, n)
    n = best[1]
    a_sagt, f_sagt, t_sagt = run([r for r in sagt if r[1] == "test"], deployed, n, ("tur", "deu"))

    ids = np.array([r[0] for r in fame])
    fold_of = {sid: k % 5 for k, sid in enumerate(np.random.RandomState(RNG_SEED).permutation(ids))}
    ok = tot = fired = 0
    for fold in range(5):
        tg = PairTagger(("fry", "nld")).fit(model, [(w, g) for sid, _, w, g in fame if fold_of[sid] != fold])
        te = [r for r in fame if fold_of[r[0]] == fold]
        a, f, t = run(te, {**deployed, ("fry", "nld"): tg}, n, ("fry", "nld"))
        ok += a * t
        tot += t
        fired += f * len(te)
    a_fame, f_fame = ok / tot, fired / len(fame)
    an.pair_taggers, an.pair_top_n = deployed, n

    # how often do the pair taggers fire on single-language text of other languages?
    other = data[(data.split == "test") & ~data.label.isin(["tur", "deu", "fry", "nld"])]
    sample = other.sample(n=min(1000, len(other)), random_state=RNG_SEED).text.tolist()
    fp = 0
    for t in sample:
        an.tag_words(t.split() or ["x"], text=t)
        fp += int(an._last_pair is not None)
    R["codemix"]["auto_pair"] = {
        "top_n": n, "val_accuracy_tuning": best[0], "sagt_test": a_sagt, "sagt_pair_detected": f_sagt,
        "fame_cv": a_fame, "fame_pair_detected": f_fame, "false_trigger_rate": fp / len(sample),
        "n_false_trigger_sample": len(sample),
        "rule_based_sagt": R["codemix"]["word_level"][0]["Word-level accuracy (fully automatic)"],
        "rule_based_fame": R["codemix"]["word_level"][1]["Word-level accuracy (fully automatic)"]}
    return n


def write_config(R, tau):
    cfg = {"auto_params": R["codemix"]["auto_params"], "pair_params": R["codemix"]["pair_params"],
           "hinglish_penalty": R["codemix"].get("hinglish_penalty", 1.5),
           "min_tokens": R["codemix"].get("hinglish_min_tokens", 1),
           "min_minority": 0.10, "min_confidence": tau,
           "pair_top_n": R["codemix"].get("auto_pair", {}).get("top_n", 5)}
    with open(os.path.join(OUT, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
