# Viva guide - LinguaScope Pro

*For a B.Tech AIML (3rd year) machine-learning project. Read this with `notebooks/LinguaScope_ML_Walkthrough.ipynb`. Every number is generated from the project's result files.*

## 1. The project in 30 seconds

LinguaScope Pro is an **offline machine-learning system** that (1) identifies the language of a text out of **106 languages**, (2) says how sure it is and answers "not sure" when it should, (3) finds which words belong to which language in **code-mixed text** such as Hinglish, and (4) converts text between languages using a translation memory. It is trained on **125,391 sentences**; the best model (a linear SVM on hashed character n-grams) reaches **97.60% accuracy** and **96.77% macro-F1** on 12,545 unseen test sentences (95% confidence interval 97.32% to 97.88%). A pruned **lite model** is 5.2 MB (instead of 34.8 MB) with 97.38% accuracy.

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
**Why did you build a new dataset?** The first prototype had 208 sentences in 8 languages - too small to trust. The new one has 125,391 sentences, 106 languages, 21 scripts, from daily-life, parliament, legal and religious text, plus real code-switched corpora.

**How did you handle class imbalance?** Each language is capped at 3,000 sentences, the SVMs use balanced class weights, and I report **macro-F1** (every language counts equally) besides accuracy.

**How did you avoid data leakage?** Sentences were normalised and de-duplicated *before* splitting; texts that appear under two labels were removed; test data was never used to choose any setting (thresholds and smoothing were tuned on validation data).

**Why did you merge some languages (e.g. Serbian/Croatian/Bosnian)?** They are written almost identically and cannot be separated from a short sentence; fastText-LID and WiLI do the same. The merges are listed in `languages.py`.

### Features and model
**What are character n-grams and why use them?** Overlapping letter sequences of length 1-5. They capture spelling patterns, work for every script, and handle unseen words and typos. The model's strongest n-grams are real markers: `the`, `you` for English; `est`, `et` for French; Devanagari markers such as `बा`, `ना` for Bhojpuri.

**What is TF-IDF?** Term frequency times inverse document frequency: n-grams frequent in a text but rare overall get high weight. I use a sub-linear tf (1 + ln tf) and L2-normalise each vector.

**What is the hashing trick?** A hash function maps each n-gram to one of 2.6 million slots, so no vocabulary has to be stored. Collisions are rare enough not to matter, and the model stays small.

**Why a linear SVM and not a deep model?** Text features are sparse and high-dimensional, where linear models are strong, fast and tiny. On identical data: SVM 97.60%, FastText 95.97%, a small Transformer trained from scratch 83.79%. McNemar's exact test between the SVM and FastText gives p = 2.0e-28, so the difference is statistically significant.

**How does a binary SVM give 106-class output?** One-vs-rest: one SVM per language; the highest score wins.

**What is the kernel / regularisation?** Linear kernel. The regularisation constant C controls the margin/error trade-off; I tested C = 0.1, 0.5 and 2 (see `outputs/tables/ml_hyperparameters.png`): validation accuracy changes by only about 0.6 points across that range.

**How do you get probabilities from an SVM?** A temperature-scaled softmax over the scores; the temperature is fitted on validation data to minimise log-loss (expected calibration error 0.66%).

**What is the 'not sure' gate?** If the highest probability is below a threshold tau (0.84, chosen on validation data), the system shows its top guesses instead of one answer. Texts it answers are right 99.13% of the time (it answers 95.50% of texts).

**How did you make the model small?** Each language keeps only its largest weights (pruning). Keeping 5,000 instead of 60,000 weights per language makes the model 6.7 times smaller for 0.22 points of accuracy.

### Evaluation
**Why not only accuracy?** With 106 classes of different sizes, accuracy hides weak languages. Macro-F1 averages per-language F1; per-language results show the hardest languages.

**How reliable is your accuracy?** Bootstrap resampling of the test set gives confidence intervals (95% confidence interval 97.32% to 97.88%). The learning curve (2,000 sentences -> 81.4%, 5,000 sentences -> 88.7%, 10,000 sentences -> 92.3%, 25,000 sentences -> 95.2%, 50,000 sentences -> 96.5%, 100,301 sentences -> 97.6%) shows the model is data-limited at small sizes and the curve flattens only slowly near the full data.

**Where does the model fail?** 77% of the errors are between languages of the same family, 44% are on texts of 20 characters or fewer, and 65% fall below the confidence threshold (so the 'not sure' gate catches them). Some "confident mistakes" are label noise in the source corpora.

**Did you compare with other tools?** Yes - langid.py, langdetect and Lingua on the same sentences (only for the languages each supports); the proposed model is higher. Caveat: my model was trained on the same kind of text as the test set, the others were not.

### Code-switching and Hinglish
**What is code-switching?** Mixing languages in one sentence, e.g. Hinglish: "Kal meeting 5 baje hai".

**How do you tag words?** Every word is scored by the language model; a **Viterbi** search picks the best label sequence with a penalty for each language change. For known pairs (Turkish-German, Frisian-Dutch) a domain-adapted logistic-regression tagger is used; the pair is detected automatically from the sentence's likely languages. Word accuracy: Turkish-German 96.45% (pair not given), Frisian-Dutch 86.25%.

**How is Hinglish detected?** A word tagger trained on Hinglish-TOP (real human-written Hinglish): a word of the Hinglish query that does not occur in the English original is romanised Hindi. Hinglish vs English accuracy: 99.17% on 3,000 held-out messages.

### Translation
**How does the translator work and what are its limits?** It looks up the closest stored sentence (TF-IDF cosine similarity, English as pivot) and abstains below a threshold. It finds stored phrases 99.84% of the time but is **not** a general translator (exact match on unseen sentences is 0.12%); neural translation needs a model I could not download offline.

## 4. Honest limitations (say these yourself before the panel asks)

* 29 of 38 scored measures reach 94%; the rest (code-mixed sentence detection, Frisian-Dutch tagging, very short texts, Hinglish flagging, translation of unseen text) are reported as measured.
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
