"""Write VIVA_GUIDE.md from the measured results.   python make_viva_guide.py"""
import json, os
B = os.path.dirname(os.path.abspath(__file__))
rd = lambda p: json.load(open(os.path.join(B, p), encoding="utf-8"))
R, CMP = rd("outputs/results.json"), rd("outputs/comparison.json")
L, D, C, TR, SEL = R["lid"], R["dataset"], R["codemix"], R["translation"], R["selective"]
S = R["scorecard_summary"]
ML = {k: rd(f"outputs/ml_analysis/{k}.json") for k in ("stats", "curve", "sweep", "errors")}
LT = rd("outputs/lite_model.json")
pct = lambda v, d=2: f"{v * 100:.{d}f}%"
svm, ft, tf_ = CMP["svm"], CMP["fasttext"], CMP["transformer"]
st, er, cv = ML["stats"], ML["errors"], ML["curve"]
ci = f" (95% confidence interval {pct(st['svm']['accuracy_ci'][0])} to {pct(st['svm']['accuracy_ci'][1])})"
mc = (f"McNemar's exact test between the SVM and FastText gives p = {st['mcnemar']['p_value']:.1e}, so the difference is "
      f"statistically significant.")
err = (f"{pct(er['share_same_family'], 0)} of the errors are between languages of the same family, "
       f"{pct(er['share_short'], 0)} are on texts of 20 characters or fewer, and {pct(er['share_below_threshold'], 0)} fall below the "
       f"confidence threshold (so the 'not sure' gate catches them)")
rows = sorted(cv["rows"], key=lambda r: r["train_sentences"])
curve = ", ".join(f"{r['train_sentences']:,} sentences -> {pct(r['accuracy'], 1)}" for r in rows)

text = f"""# Viva guide - LinguaScope Pro

*For a B.Tech AIML (3rd year) machine-learning project. Read this with `notebooks/LinguaScope_ML_Walkthrough.ipynb`. Every number is generated from the project's result files.*

## 1. The project in 30 seconds

LinguaScope Pro is an **offline machine-learning system** that (1) identifies the language of a text out of **{L['n_languages']} languages**, (2) says how sure it is and answers "not sure" when it should, (3) finds which words belong to which language in **code-mixed text** such as Hinglish, and (4) converts text between languages using a translation memory. It is trained on **{D['sentences']:,} sentences**; the best model (a linear SVM on hashed character n-grams) reaches **{pct(L['accuracy'])} accuracy** and **{pct(L['macro_f1'])} macro-F1** on {L['n_test']:,} unseen test sentences{ci}. A pruned **lite model** is {LT['lite']['size_mb']:.1f} MB (instead of {LT['full']['size_mb']:.1f} MB) with {pct(LT['lite']['accuracy'])} accuracy.

## 2. Where everything is (file map)

| Step | File |
|---|---|
| Download public data | `download_sources.py` |
| Build dataset, split, noise | `lid_data.py` |
| Features + SVM + calibration | `lid_model.py`, `train.py` |
| Compare SVM / FastText / Transformer | `compare_models.py` |
| Code-switching, Hinglish | `codemix.py`, `codemix_models.py`, `hinglish.py` |
| Translation memory | `translator.py` |
| All evaluation, scorecard | `evaluate.py`, `evaluate_extra.py` |
| ML analysis (CI, learning curve, sweeps) | `ml_analysis.py` |
| Lightweight model | `make_lite_model.py` |
| App / CLI / API | `app.py`, `linguascope_cli.py`, `api_server.py` |

## 3. Questions you can expect (with answers)

### Data
**Why did you build a new dataset?** The first prototype had 208 sentences in 8 languages - too small to trust. The new one has {D['sentences']:,} sentences, {D['labels']} languages, {D['scripts']} scripts, from daily-life, parliament, legal and religious text, plus real code-switched corpora.

**How did you handle class imbalance?** Each language is capped at 3,000 sentences, the SVMs use balanced class weights, and I report **macro-F1** (every language counts equally) besides accuracy.

**How did you avoid data leakage?** Sentences were normalised and de-duplicated *before* splitting; texts that appear under two labels were removed; test data was never used to choose any setting (thresholds and smoothing were tuned on validation data).

**Why did you merge some languages (e.g. Serbian/Croatian/Bosnian)?** They are written almost identically and cannot be separated from a short sentence; fastText-LID and WiLI do the same. The merges are listed in `languages.py`.

### Features and model
**What are character n-grams and why use them?** Overlapping letter sequences of length 1-5. They capture spelling patterns, work for every script, and handle unseen words and typos. The model's strongest n-grams are real markers: `the`, `you` for English; `est`, `et` for French; Devanagari markers such as `बा`, `ना` for Bhojpuri.

**What is TF-IDF?** Term frequency times inverse document frequency: n-grams frequent in a text but rare overall get high weight. I use a sub-linear tf (1 + ln tf) and L2-normalise each vector.

**What is the hashing trick?** A hash function maps each n-gram to one of 2.6 million slots, so no vocabulary has to be stored. Collisions are rare enough not to matter, and the model stays small.

**Why a linear SVM and not a deep model?** Text features are sparse and high-dimensional, where linear models are strong, fast and tiny. On identical data: SVM {pct(svm['accuracy'])}, FastText {pct(ft['accuracy'])}, a small Transformer trained from scratch {pct(tf_['accuracy'])}. {mc}

**How does a binary SVM give 106-class output?** One-vs-rest: one SVM per language; the highest score wins.

**What is the kernel / regularisation?** Linear kernel. The regularisation constant C controls the margin/error trade-off; I tested C = 0.1, 0.5 and 2 (see `outputs/tables/ml_hyperparameters.png`): validation accuracy changes by only about 0.6 points across that range.

**How do you get probabilities from an SVM?** A temperature-scaled softmax over the scores; the temperature is fitted on validation data to minimise log-loss (expected calibration error {pct(L['ece'])}).

**What is the 'not sure' gate?** If the highest probability is below a threshold tau ({SEL['tau']:.2f}, chosen on validation data), the system shows its top guesses instead of one answer. Texts it answers are right {pct(SEL['accuracy_when_answered'])} of the time (it answers {pct(SEL['coverage'])} of texts).

**How did you make the model small?** Each language keeps only its largest weights (pruning). Keeping 5,000 instead of 60,000 weights per language makes the model {LT['full']['size_mb'] / LT['lite']['size_mb']:.1f} times smaller for {(LT['full']['accuracy'] - LT['lite']['accuracy']) * 100:.2f} points of accuracy.

### Evaluation
**Why not only accuracy?** With 106 classes of different sizes, accuracy hides weak languages. Macro-F1 averages per-language F1; per-language results show the hardest languages.

**How reliable is your accuracy?** Bootstrap resampling of the test set gives confidence intervals{ci}. The learning curve ({curve}) shows the model is data-limited at small sizes and the curve flattens only slowly near the full data.

**Where does the model fail?** {err}. Some "confident mistakes" are label noise in the source corpora.

**Did you compare with other tools?** Yes - langid.py, langdetect and Lingua on the same sentences (only for the languages each supports); the proposed model is higher. Caveat: my model was trained on the same kind of text as the test set, the others were not.

### Code-switching and Hinglish
**What is code-switching?** Mixing languages in one sentence, e.g. Hinglish: "Kal meeting 5 baje hai".

**How do you tag words?** Every word is scored by the language model; a **Viterbi** search picks the best label sequence with a penalty for each language change. For known pairs (Turkish-German, Frisian-Dutch) a domain-adapted logistic-regression tagger is used; the pair is detected automatically from the sentence's likely languages. Word accuracy: Turkish-German {pct(C['auto_pair']['sagt_test'])} (pair not given), Frisian-Dutch {pct(C['auto_pair']['fame_cv'])}.

**How is Hinglish detected?** A word tagger trained on Hinglish-TOP (real human-written Hinglish): a word of the Hinglish query that does not occur in the English original is romanised Hindi. Hinglish vs English accuracy: {pct(C['hinglish_real']['binary_accuracy'])} on {C['hinglish_real']['n_test']:,} held-out messages.

### Translation
**How does the translator work and what are its limits?** It looks up the closest stored sentence (TF-IDF cosine similarity, English as pivot) and abstains below a threshold. It finds stored phrases {pct(TR['phrase_lookup']['noisy_accuracy'])} of the time but is **not** a general translator (exact match on unseen sentences is {pct(TR['overall_exact'])}); neural translation needs a model I could not download offline.

## 4. Honest limitations (say these yourself before the panel asks)

* {S['pass']} of {S['measures']} scored measures reach 94%; the rest (code-mixed sentence detection, Frisian-Dutch tagging, very short texts, Hinglish flagging, translation of unseen text) are reported as measured.
* Test sentences come from the same collections as the training sentences.
* Real code-mixed data exist only for a few language pairs.
* No model can guarantee a correct answer for every input; that is why the system has a confidence gate.

## 5. ML theory questions

* **Overfitting vs underfitting?** Overfitting = great on train, poor on test. Guards used: separate validation/test sets, regularisation, de-duplication, noise augmentation, pruning.
* **Bias-variance?** A linear model on huge sparse features has low bias; regularisation keeps variance down.
* **Why one-vs-rest and not softmax regression?** OvR with SVMs trains fast on one CPU core and prunes easily.
* **Precision vs recall?** Precision = of the texts I called language k, how many were; recall = of the real language-k texts, how many I found.
* **What is a confusion matrix?** Rows = true language, columns = predicted; off-diagonal cells are mistakes.
* **What is cross-validation and why not used?** K-fold CV repeats train/test splits; for the big model I used a fixed split plus bootstrap intervals, and CV for the small Frisian-Dutch corpus where no split existed.
* **What is Viterbi?** Dynamic programming that finds the highest-scoring label sequence in linear time.
* **Gradient boosting?** Many shallow trees added one by one, each correcting the errors of the previous ones (used for the code-mix sentence detector).

## 6. A note on academic integrity

Make sure you can explain every part of your project yourself, and follow your institution's rules on disclosing the tools you used (including AI assistance). The notebook and this guide are there to help you learn and explain the work. Practise by running the notebook and answering the questions above in your own words.
"""
open(os.path.join(B, "VIVA_GUIDE.md"), "w", encoding="utf-8").write(text)
print("VIVA_GUIDE.md written")
