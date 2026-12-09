"""Create notebooks/LinguaScope_ML_Walkthrough.ipynb   (python make_notebook.py)"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t))
code = lambda t: C.append(nbf.v4.new_code_cell(t))

md("""# LinguaScope Pro - machine-learning walkthrough

This notebook explains the machine-learning pipeline of the project step by step, using the project's own data and trained model.
Run the cells from top to bottom (about 2 minutes). Every number printed here comes from the project files.

**The problem.** Given a short text, predict which of 106 languages it is written in, say how sure the model is, and (for mixed text such as Hinglish) say which words belong to which language.

**The ML pipeline:** data -> split -> preprocessing -> features -> model -> calibration -> evaluation -> error analysis.""")

code("""import os, sys, json
sys.path.insert(0, os.path.abspath('..'))
os.chdir(os.path.abspath('..'))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option('display.max_colwidth', 80)
data = pd.read_csv('data/language_dataset.csv')
print(data.shape)
data.head()""")

md("""## 1. Data and the train / validation / test split

* **train** (80%) - the model learns from these sentences,
* **validation** (10%) - used to choose settings (calibration, thresholds),
* **test** (10%) - touched only for the final measurement, so the score is an honest estimate.

Duplicates were removed *before* splitting, so a sentence cannot be in both train and test (this is called **data leakage**).""")
code("""print(data.split.value_counts())
counts = data.label.value_counts()
print('languages:', data.label.nunique(), '| smallest class:', counts.min(), '| largest class:', counts.max())
counts.head(25).plot.bar(figsize=(11,3), color='#2A9D8F', title='Sentences per language (top 25; cap = 3,000)');""")

md("""## 2. Preprocessing

Unicode normalisation, lower-casing, URLs removed, digits mapped to 0. Then 20% of the training sentences are copied with *chat-style noise* (typos, missing punctuation, emoji). This is **data augmentation**: it teaches the model to cope with real messages.""")
code("""from lid_model import preprocess
from lid_data import add_noise
import random
s = 'Where is the railway station? Call 9876543210 http://x.co'
print(preprocess(s))
rng = random.Random(1)
for _ in range(3): print(add_noise('Where is the railway station?', rng))""")

md("""## 3. Features: character n-grams + TF-IDF + hashing

A computer cannot read text, so each text becomes a long vector of numbers.
* **Character n-grams** (1 to 5 letters inside words) capture spelling patterns, e.g. `the`, `ing`. They work for every script and for unseen words.
* **TF-IDF** gives high weight to n-grams that are frequent in a text but rare overall.
* **Hashing trick**: instead of storing a dictionary of millions of n-grams, each n-gram is mapped by a hash function to one of 2.6 million slots. No dictionary is needed, so the model stays small.""")
code("""from lid_model import LIDModel
model = LIDModel.load('outputs/model.joblib')
X = model.transform(['Bonjour tout le monde', 'Hello everyone'])
print('feature matrix:', X.shape, '| non-zero features per text:', X.getnnz(axis=1))
analyzer = model._char.build_analyzer()
print(analyzer('the cat')[:25])""")

md("""## 4. The model: one linear SVM per language

For each language k a **linear support vector machine** learns a weight vector w_k and bias b_k; the language score is s_k(x) = w_k . x + b_k. This is *one-vs-rest* classification: 106 binary classifiers, and the highest score wins.
Why a linear SVM? Text features are very high-dimensional and sparse, which is exactly where linear models are accurate, fast and small. The comparison with FastText and a Transformer (project paper, Table 5) confirms this on our data.

**Pruning**: only the largest weights of each language are kept (sparse matrix) so the saved model is 35 MB (5 MB for the lite model).""")
code("""print('classes:', len(model.classes_))
print('stored non-zero weights:', model.coef_.nnz, '| temperature:', round(model.temperature_, 1))
print(model.predict_top_k('Mujhe aaj bazaar jana hai', 3))""")

md("""## 5. What did the model learn? (interpretability)

The n-grams with the largest weight for a language are its fingerprints. They are real linguistic markers: the model is not memorising sentences.""")
code("""g = json.load(open('outputs/ml_analysis/ngrams.json'))
for lang in ['English','French','German','Hindi','Bhojpuri','Maithili']:
    print(f'{lang:10s}', '  '.join(n for n,_ in g[lang][:8]))""")

md("""## 6. Calibrated confidence and the 'not sure' gate

An SVM gives scores, not probabilities. A **temperature-scaled softmax** turns scores into probabilities, with the temperature fitted on the *validation* set. A threshold tau on the highest probability decides whether to answer or say 'not sure'.
Calibration is checked with the **expected calibration error (ECE)**.""")
code("""test = data[data.split=='test']
proba = model.predict_proba(test.text.tolist())
pred = np.array(model.classes_)[proba.argmax(1)]
conf = proba.max(1); ok = pred == test.label.values
for tau in [0.0, 0.5, 0.835, 0.955]:
    m = conf >= tau
    print(f'confidence >= {tau:5.3f}: answers {m.mean():6.1%} of texts, right {ok[m].mean():6.2%}')""")

md("""## 7. Evaluation metrics

* **Accuracy** - share of correct predictions. * **Precision / recall / F1** per language; **macro-F1** averages languages equally (so small languages count as much as big ones). * **Confusion matrix** shows which languages are mixed up.""")
code("""from sklearn.metrics import accuracy_score, classification_report, f1_score
print('accuracy :', round(accuracy_score(test.label, pred), 4))
print('macro-F1 :', round(f1_score(test.label, pred, average='macro'), 4))
rep = pd.DataFrame(classification_report(test.label, pred, output_dict=True, zero_division=0)).T
rep.sort_values('f1-score').head(8)""")

md("""## 8. Error analysis - the most important step

Looking at *why* the model fails guides improvement.""")
code("""e = json.load(open('outputs/ml_analysis/errors.json'))
print({k: (round(v,3) if isinstance(v,float) else v) for k,v in e.items() if k!='confident_mistakes'})
pd.DataFrame(e['confident_mistakes']).head(8)""")

md("""**Reading the result:** most errors are between languages of the same family (e.g. Slovenian vs Serbo-Croatian), many are very short texts, and some 'confident mistakes' are *label noise* in the source data (a Malay sentence labelled Central Dusun). The confidence gate catches about two thirds of all errors.

## 9. Learning curve - does more data help?""")
code("""c = pd.DataFrame(json.load(open('outputs/ml_analysis/curve.json'))['rows'])
plt.figure(figsize=(6.5,3.6)); plt.plot(c.train_sentences, c.accuracy*100, 'o-', color='#2A9D8F')
plt.xscale('log'); plt.xlabel('training sentences'); plt.ylabel('test accuracy (%)'); plt.grid(alpha=.3); plt.title('Learning curve'); plt.show()
c""")

md("""## 10. Code-switching (mixed-language text)

Real messages mix languages ('Kal meeting 5 baje hai'). Three extra components:
1. Every word is scored by the same model and the labels are smoothed by the **Viterbi algorithm**, which charges a penalty for every language change.
2. A **gradient-boosted classifier** decides whether a whole sentence is code-mixed, using pair-independent features.
3. A **logistic-regression word tagger** (trained on real Hinglish data) labels words as romanised Hindi or English.""")
code("""from linguascope import analyze_text
for s in ['Kal meeting 5 baje hai, please time pe aana',
          'Em ben hep DVD baktim ondan sonra Vokabel habe ich gelernt',
          'The weather today is very pleasant']:
    r = analyze_text(s); m = r['code_mixed']
    print(s); print('  ->', r['language'], '| mixed:', m['is_code_mixed'], '|', ' '.join(f'{t}/{l}' for t,l in m['tokens'] if l)); print()""")

md("""## 11. Try it yourself""")
code("""from linguascope import detect_language
for text in ['Je voudrais un café', 'Ich habe Hunger', 'Hola', 'मुझे चाय पसंद है']:
    r = detect_language(text)
    print(f"{text:25s} -> {r['language']:12s} {r['confidence']:.0%}  reliable={r['reliable']}")""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "notebooks/LinguaScope_ML_Walkthrough.ipynb")
print("notebook written with", len(C), "cells")
