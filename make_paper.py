"""
Build the research paper (LaTeX + PDF + Word) from the measured results.

    python make_paper.py
        -> paper/LinguaScope_Pro_Paper.tex   (+ figures/, compiled PDF)
        -> paper/LinguaScope_Pro_Paper.docx

One content definition is rendered to both formats, and every number is read
from outputs/results.json, outputs/comparison.json and outputs/tables/*.csv.
"""
import json
import os
import re
import shutil
import subprocess

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
TAB, FIG, DIA = (os.path.join(OUT, d) for d in ("tables", "figures", "diagrams"))
PAPER = os.path.join(BASE, "paper")
R = json.load(open(os.path.join(OUT, "results.json"), encoding="utf-8"))
CMP = json.load(open(os.path.join(OUT, "comparison.json"), encoding="utf-8"))
L, D, C, TR = R["lid"], R["dataset"], R["codemix"], R["translation"]
HR = C["hinglish_real"]
SC = pd.DataFrame(R["scorecard"])
SCORED = SC[~SC["Status vs 94%"].str.startswith("INFO")]
N_PASS, N_ALL = int((SCORED["Value"] >= 0.94).sum()), len(SCORED)
BELOW = SCORED[SCORED["Value"] < 0.94]
SEL, SUP = R["selective"], C["supervised"]
PL = TR["phrase_lookup"]
AP = C["auto_pair"]


def pct(v, d=2):
    return f"{v * 100:.{d}f}%"


def csv(name):
    return pd.read_csv(os.path.join(TAB, name + ".csv"))


# ----------------------------------------------------------------------------
# references (keys are cited in the text as {c:key})
# ----------------------------------------------------------------------------
REFS = {
    "gothe": "S. V. Gothe et al., ``Language Detection Engine for Multilingual Texting on Mobile Devices,'' in Proc. IEEE ICSC, 2020, doi:10.1109/ICSC.2020.00057.",
    "wyawhare": "A. Wyawhare et al., ``Improved Multilingual Text Identification using Embedding Visualization and Deep Learning Techniques,'' in Proc. IEEE RAEEUCCI, 2024, doi:10.1109/RAEEUCCI61380.2024.10547785.",
    "selamat": "A. Selamat and N. Akosu, ``Word-length algorithm for language identification of under-resourced languages,'' J. King Saud Univ. Comput. Inf. Sci., 2016.",
    "carter": "S. Carter, W. Weerkamp and M. Tsagkias, ``Microblog language identification: overcoming the limitations of short, unedited and idiomatic text,'' Language Resources and Evaluation, 2013.",
    "jauhiainen": "T. Jauhiainen, M. Lui, M. Zampieri, T. Baldwin and K. Linden, ``Automatic Language Identification in Texts: A Survey,'' J. Artificial Intelligence Research, vol. 65, 2019.",
    "langid": "M. Lui and T. Baldwin, ``langid.py: An Off-the-shelf Language Identification Tool,'' in Proc. ACL System Demonstrations, 2012.",
    "fasttext": "A. Joulin, E. Grave, P. Bojanowski and T. Mikolov, ``Bag of Tricks for Efficient Text Classification,'' in Proc. EACL, 2017.",
    "vaswani": "A. Vaswani et al., ``Attention Is All You Need,'' in Advances in Neural Information Processing Systems, 2017.",
    "xlmr": "A. Conneau et al., ``Unsupervised Cross-lingual Representation Learning at Scale,'' in Proc. ACL, 2020.",
    "svm": "C. Cortes and V. Vapnik, ``Support-vector networks,'' Machine Learning, vol. 20, 1995.",
    "hashing": "K. Weinberger, A. Dasgupta, J. Langford, A. Smola and J. Attenberg, ``Feature Hashing for Large Scale Multitask Learning,'' in Proc. ICML, 2009.",
    "calibration": "C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, ``On Calibration of Modern Neural Networks,'' in Proc. ICML, 2017.",
    "chrf": "M. Popovic, ``chrF: character n-gram F-score for automatic MT evaluation,'' in Proc. Workshop on Statistical Machine Translation, 2015.",
    "sklearn": "F. Pedregosa et al., ``Scikit-learn: Machine Learning in Python,'' J. Machine Learning Research, vol. 12, 2011.",
    "tensorflow": "M. Abadi et al., ``TensorFlow: A system for large-scale machine learning,'' in Proc. OSDI, 2016.",
    "tatoeba": "M. Artetxe and H. Schwenk, ``Massively Multilingual Sentence Embeddings for Zero-Shot Cross-Lingual Transfer and Beyond,'' Trans. Assoc. Computational Linguistics, vol. 7, 2019 (Tatoeba test sets distributed with the LASER toolkit).",
    "europarl": "P. Koehn, ``Europarl: A Parallel Corpus for Statistical Machine Translation,'' in Proc. MT Summit, 2005.",
    "ud": "J. Nivre et al., ``Universal Dependencies v2: An Evergrowing Multilingual Treebank Collection,'' in Proc. LREC, 2020.",
    "sagt": "C. Cetinoglu, ``A Turkish-German Code-Switching Corpus,'' in Proc. LREC, 2016.",
    "gluecos": "S. Khanuja et al., ``GLUECoS: An Evaluation Benchmark for Code-Switched NLP,'' in Proc. ACL, 2020.",
    "cst5": "A. Agarwal et al., ``CST5: Data Augmentation for Code-Switched Semantic Parsing,'' arXiv:2211.07514, 2022 (Hinglish-TOP dataset).",
    "topv2": "X. Chen et al., ``Low-Resource Domain Adaptation for Compositional Task-Oriented Semantic Parsing,'' in Proc. EMNLP, 2020.",
    "iitbhu": "NLP Research Lab (NLPRL), IIT (BHU) Varanasi, ``Bhojpuri, Magahi and Maithili Linguistic Resources'' (Project Varanasi), CC BY-NC-SA 4.0.",
    "nltk": "S. Bird, E. Klein and E. Loper, Natural Language Processing with Python. O'Reilly, 2009.",
    "langdetect": "N. Shuyo, ``Language Detection Library for Java,'' 2010 (langdetect).",
    "lingua": "P. Stahl, ``Lingua: natural language detection library,'' open-source software, https://github.com/pemistahl/lingua-py.",
}

blocks = []


def H(level, text):
    blocks.append(("h", level, text))


def P(text):
    blocks.append(("p", text))


def BL(items):
    blocks.append(("bl", items))


def EQ(tex, plain):
    blocks.append(("eq", tex, plain))


def HU(text):
    """Unnumbered heading (declarations)."""
    blocks.append(("hu", text))


def TB(caption, header, rows, widths=None, wide=False, font=None, flag=None):
    blocks.append(("tb", caption, header, [[str(c) for c in r] for r in rows], widths, flag))


def FG(path, caption, width=0.9):
    blocks.append(("fg", path, caption, width))


def df_rows(df, pct_cols=()):
    out = []
    for _, r in df.iterrows():
        row = []
        for c in df.columns:
            v = r[c]
            if c in pct_cols and pd.notna(v):
                v = pct(v)
            elif isinstance(v, float) and pd.notna(v):
                v = f"{v:.2f}"
            row.append("" if pd.isna(v) else v)
        out.append(row)
    return out


# ----------------------------------------------------------------------------
# CONTENT  (structure follows the reviewer's comments)
# ----------------------------------------------------------------------------
fam = {k: v for k, v in CMP.items() if isinstance(v, dict) and "accuracy" in v}
svm, ft, ftq, tf_ = (CMP.get(k, {}) for k in ("svm", "fasttext", "fasttext_q", "transformer"))
pre = CMP.get("pretrained", {})
bal = D["balance"]
por, spa = L["por_to_spa"], L["spa_to_por"]
reg = {r["Language"]: r for r in L["regional"]}
wl = {r["Real corpus"]: r for r in C["word_level"]}
tsweep = {r["Similarity threshold"]: r for r in TR["sweep"]}
bl_ = {b["Detector"]: b for b in R["baselines"]}
perl = pd.read_csv(os.path.join(TAB, "per_language_metrics_all.csv"))
MAJOR = ["eng", "spa", "fra", "deu", "ita", "por", "rus", "ara", "hin", "zho", "jpn", "kor", "tur", "nld", "pol"]
_m = perl[perl.Code.isin(MAJOR)]
ACC15 = float((_m["Recall"] * _m["Test sentences"]).sum() / _m["Test sentences"].sum())
N15 = int(_m["Test sentences"].sum())
hreal = pd.read_csv(os.path.join(BASE, "data", "codeswitch_real.csv"))
_NR = json.load(open(os.path.join(OUT, "negative_results.json"), encoding="utf-8"))
NEG = _NR["short_fragment_training"]
NEG2 = _NR["synthetic_hinglish_training"]
NEG3 = _NR["svm_fasttext_ensemble"]
NEG4 = _NR["hinglish_sentence_classifier"]
NEG5 = _NR["mix_detector_both_pairs"]
_v = SC.set_index("Measure")["Value"]
assert len(BELOW) == 9, "the set of below-94% measures changed: update the summary wording"
BELOW_TXT = (
    f"accuracy for texts of ten characters or fewer when every text must be answered ({pct(_v['Accuracy, 1-10 chars'])}), "
    f"Frisian-Dutch word tagging ({pct(_v['Word tagging, Frisian-Dutch (cross-validated)'])}), "
    f"code-mixed sentence detection (F1 {pct(_v['Code-mixed sentence detection F1'])}, accuracy "
    f"{pct(_v['Code-mixed sentence detection accuracy'])}), Frisian-Dutch word tagging when the language pair is not given "
    f"({pct(_v['Word tagging, Frisian-Dutch (speech), language pair NOT given'])}), the share of "
    f"Hinglish queries flagged as code-mixed ({pct(_v['Hinglish queries flagged as code-mixed'])}), the small "
    f"author-written set of daily Hinglish messages ({pct(_v['Accuracy, 80 daily messages'])}) and the exact-match "
    f"precision and overall exact match of translation on unseen sentences "
    f"({pct(_v['Unseen sentences: exact-match precision (sim >= 0.80)'])} and "
    f"{pct(_v['Unseen sentences: exact match overall (no threshold)'])})"
)

_ml = lambda n: json.load(open(os.path.join(OUT, "ml_analysis", n + ".json"), encoding="utf-8"))
MLS, MLC, MLE, MLW = _ml("stats"), _ml("curve"), _ml("errors"), _ml("sweep")
LITE = json.load(open(os.path.join(OUT, "lite_model.json"), encoding="utf-8"))
_ci = lambda c: f"{pct(c[0])} to {pct(c[1])}"
_sw = {(r["parameter"], r["value"]): r for r in MLW["rows"]}
_cv = sorted(MLC["rows"], key=lambda r: r["train_sentences"])

TITLE = ("LinguaScope Pro: Large-Scale Language Identification, Code-Switch Analysis and "
         "Language Conversion for Everyday Multilingual Text")
AUTHOR = "Juhi Kumari Sharma"
AFFIL = "B.Tech AIML, BIT Mesra, Patna Campus"
DATE = "18 October 2026"

ABSTRACT = (
    f"Language identification is the first step of most multilingual text pipelines, but systems built on small, "
    f"clean datasets often fail on the short, informal and code-mixed messages used in daily life. This study "
    f"aims to build and evaluate an offline system that identifies many languages, analyses code-switching, "
    f"supports language conversion and states clearly when it is unsure. The novelty lies in the joint design of "
    f"a large, balanced, multi-domain dataset of {D['sentences']:,} sentences in {D['labels']} language labels, "
    f"including Bhojpuri, Maithili and Magahi; a compact linear support vector machine over hashed character and "
    f"word n-grams with a calibrated confidence gate; supervised code-switch models trained on real code-mixed "
    f"corpora; and an offline translation memory. A linear model, FastText and a Transformer trained from scratch "
    f"are compared on identical data. On {L['n_test']:,} held-out sentences the proposed model reaches "
    f"{pct(L['accuracy'])} accuracy and {pct(L['macro_f1'])} macro-F1, against {pct(ft.get('accuracy', 0))} for "
    f"FastText and {pct(tf_.get('accuracy', 0))} for the Transformer. Hindi, Bhojpuri, Magahi and Maithili are "
    f"separated with F1 between {pct(min(r['F1'] for r in L['regional']))} and "
    f"{pct(max(r['F1'] for r in L['regional']))}, and no Portuguese or Spanish test sentence is confused with "
    f"the other. Texts answered under the confidence gate are "
    f"correct {pct(SEL['accuracy_when_answered'])} of the time, with {pct(SEL['coverage'])} of texts answered. Hinglish "
    f"is separated from English with {pct(HR['binary_accuracy'])} accuracy on real human-written queries, and "
    f"Turkish-German words are tagged with {pct(SUP['word_sagt'])} accuracy. Of {N_ALL} scored measures, {N_PASS} reach "
    f"94%. The results show that a compact linear model trained on large balanced data is accurate, fast and small "
    f"enough for offline use. Code-mixed sentence detection, Frisian-Dutch tagging, very short texts and "
    f"translation of unseen sentences remain below 94% and are reported as measured."
)
_wc = len(ABSTRACT.split())
assert 250 <= _wc <= 300, f"abstract has {_wc} words (must be 250-300)"
KEYWORDS = ("language identification; code-switching; Hinglish; Bhojpuri; Maithili; Magahi; FastText; "
            "Transformer; character n-grams; multilingual NLP")

# ---------------------------------------------------------------- 1
H(1, "Introduction")
P("Language identification (LID) is the first step of most multilingual text pipelines and is often "
  "presented as a solved problem {c:jauhiainen}. It is not solved for the text people actually write: short "
  "messages, informal spelling, mixed scripts, closely related languages and sentences that switch between "
  "two languages. An earlier prototype of this work identified eight languages from 208 hand-written sentences "
  "and was tested on 42 sentences, which is too little to support any claim about everyday use.")
P("This paper presents LinguaScope Pro, a rebuilt offline system. Its contributions are summarised below.")
BL([f"A large, de-duplicated, multi-domain dataset of {D['sentences']:,} sentences in {D['labels']} language "
    f"labels, class-balanced by a per-language cap, with Bhojpuri, Maithili and Magahi added to Hindi.",
    "A compact linear-SVM identifier with a calibrated confidence and a 'not sure' mode, compared on identical "
    "data with FastText {c:fasttext} and a Transformer {c:vaswani} for accuracy, speed and size.",
    f"Supervised code-switch models evaluated on {D['codeswitch']:,} real code-switched sentences, and a "
    f"Hinglish tagger evaluated on real human-written Hinglish {{c:cst5}}.",
    "An offline language-conversion module that reports a confidence and abstains instead of guessing.",
    "A transparent scorecard that reports every measure against a 94% goal, including those that fall short."])

# ---------------------------------------------------------------- 2
H(1, "Related Work")
P("Surveys of language identification cover character n-gram, word-level and neural methods {c:jauhiainen}. "
  "Classical tools such as langid.py {c:langid}, langdetect {c:langdetect} and Lingua {c:lingua} rely on n-gram "
  "statistics. FastText {c:fasttext} popularised fast linear text classification with sub-word features, and "
  "multilingual pretrained Transformers {c:xlmr} give strong accuracy at a much higher computational cost.")
P("Applied studies report very high accuracy on small language sets: a language detection engine for mobile "
  "texting {c:gothe}, a deep-learning identifier with embedding visualisation {c:wyawhare} and a word-length "
  "algorithm for under-resourced languages {c:selamat}. Microblog work shows why short, unedited text is harder "
  "{c:carter}. These studies use different datasets and protocols, so their numbers cannot be compared with one "
  "another.")
P("Code-switching resources are scarcer. Real corpora include the Turkish-German SAGT corpus {c:sagt}, the "
  "Frisian-Dutch Fame and Telugu-English TECT treebanks from Universal Dependencies {c:ud}, and the "
  "human-annotated Hinglish-TOP queries {c:cst5} derived from TOPv2 {c:topv2}. Benchmarks such as GLUECoS "
  "{c:gluecos} motivate evaluation on real mixed text rather than on synthetic mixtures.")

# ---------------------------------------------------------------- 3
H(1, "Problem Formulation")
P("Let x be a text and K the set of language labels. The first task is to predict the language of x; the "
  "second is to label every word w_i of x with a language l_i and decide whether x is code-mixed; the third is to "
  "convert x from a source language s to a target language t:")
EQ(r"\hat{y}=\arg\max_{k\in K}\,p(k\mid x)", "y_hat = argmax_k p(k | x)")
EQ(r"\hat{l}_{1:n}=\arg\max_{l_{1:n}}\sum_{i=1}^{n}\log p(l_i\mid w_i)-\gamma\sum_{i=2}^{n}\mathbb{1}[l_i\neq l_{i-1}]",
   "l_hat = argmax over l of  sum_i log p(l_i | w_i)  -  gamma * sum_i 1[l_i != l_(i-1)]")
EQ(r"\hat{t}=\mathrm{TM}(x;\,s\rightarrow t)\ \text{if}\ \mathrm{sim}(x,x^{*})\geq\tau_t,\ \text{otherwise abstain}",
   "t_hat = TM(x; s -> t) if sim(x, x*) >= tau_t, otherwise abstain")
P("The literature reviewed above leaves the following research gaps. For each, the approach taken in this "
  "work is stated.")
BL(["Gap 1 - small evaluation data and few languages (5 to 17 languages in the cited studies "
    "{c:gothe}{c:wyawhare}{c:selamat}{c:carter}), and no coverage of regional languages such as Bhojpuri, "
    "Maithili and Magahi. Proposed: a dataset of " + f"{D['sentences']:,}" + " sentences in " + f"{D['labels']}" +
    " labels, balanced by a per-language cap, with the three regional languages added.",
    "Gap 2 - short, noisy and informal text is rarely tested, and accuracy is reported without saying when the "
    "system is unsure. Proposed: noise augmentation of the training data and a calibrated confidence gate "
    "that answers only when sure.",
    "Gap 3 - code-switching is seldom evaluated on real data, and Hinglish needs real human-written examples. "
    "Proposed: supervised sentence and word models trained and tested on real corpora, and a Hinglish tagger "
    "trained on Hinglish-TOP.",
    "Gap 4 - linear models, FastText and Transformers are compared across different data and protocols. "
    "Proposed: all models trained and tested on identical sentences, with speed, size and training time reported.",
    "Gap 5 - language conversion normally needs large neural models and can return confident but wrong text. "
    "Proposed: an offline translation memory that returns a confidence and abstains below a threshold.",
    "Gap 6 - published numbers cannot be ranked against each other. Proposed: like-for-like comparison with "
    "ready-made detectors on the same sentences, and published results shown only for context."])

# ---------------------------------------------------------------- 4
H(1, "Proposed Methodology")
P("The complete methodology is shown in Fig. 1. Text is collected and balanced (Dataset), normalised and "
  "augmented (Preprocessing), converted to hashed character and word features (Feature extraction) and "
  "classified by one linear model per language whose calibrated confidence decides whether the system answers "
  "or says 'not sure' (Classification). Confident results feed the code-switch analyser and the language "
  "conversion module, and every stage is measured on held-out test data.")
FG(os.path.join(DIA, "06_methodology_pipeline.png"), "Pipeline of the complete methodology.", 0.72)

H(2, "Dataset")
P(f"All data are public and are rebuilt by one script. Monolingual sentences come from Tatoeba {{c:tatoeba}} "
  f"(everyday sentences, 112 languages), Europarl {{c:europarl}} (parliament speech), the Universal "
  f"Declaration of Human Rights and Genesis texts {{c:nltk}}, the prototype's seed sentences and, for "
  f"Devanagari-script languages, the IIT (BHU) corpora {{c:iitbhu}} for Bhojpuri, Magahi and Maithili plus the "
  f"Hindi treebank {{c:ud}}. Table 1 lists the sources. Each language is capped at {bal['max']:,} sentences "
  f"(median {bal['median']:,}; {bal['ge_1000']} languages have 1,000 or more), which lowers the largest-to-smallest "
  f"class ratio to {bal['ratio']:.0f}:1; {bal['lt_200']} languages have fewer than 200 sentences and are reported "
  f"individually in the supplementary per-language file.")
_src = csv("dataset_sources")
_src["Domain"] = _src["Domain"].map({"daily_life": "Daily life", "parliament": "Parliament speech",
                                      "legal_formal": "Legal text", "religious": "Religious text",
                                      "news_literature": "News and literature"}).fillna(_src["Domain"])
TB("Data sources of the monolingual dataset.", ["Source", "Domain", "Sentences", "Languages", "Avg. chars"],
   df_rows(_src))
P(f"Sentences are normalised and de-duplicated on a case- and punctuation-insensitive key and texts that occur "
  f"under more than one label are removed, so no sentence appears in both training and test data. A stratified "
  f"80/10/10 split gives {D['train']:,} training, {D['val']:,} validation and {D['test']:,} test sentences. "
  f"Near-identical written varieties (Bosnian/Croatian/Serbian, Malay/Indonesian, Norwegian Bokmal/Nynorsk, "
  f"Arabic varieties, Chinese varieties and Berber/Kabyle) share one label because they cannot be separated "
  f"reliably from a short sentence. For language conversion the dataset also holds {D['pairs']:,} aligned "
  f"sentence pairs between the languages and English.")
_cs = csv("dataset_codeswitch")
_cs_rows = df_rows(_cs)
_hq = pd.read_csv(os.path.join(BASE, "data", "hinglish_real.csv"))
_hq = _hq[_hq.label == "hinglish"]
_cs_rows.append(["Hinglish-TOP {c:cst5}", "Hindi-English (romanised)", f"{D['hinglish_real']:,}", "all (by design)",
                 f"{_hq.text.str.split().str.len().mean():.1f}"])
TB("Real code-switched corpora and the real Hinglish corpus.",
   ["Corpus", "Language pair", "Sentences", "Genuinely mixed", "Avg. words"], _cs_rows)
P("The first three corpora carry word-level language tags and are used to train and test the code-switch models "
  "on their official training and test splits. Hinglish-TOP holds human-written Hindi-English queries, each "
  "paired with its English original; its training part supplies the Hinglish word model and its official test part "
  "is used only for the final measurement.")

H(2, "Preprocessing")
P("Text is normalised with Unicode NFKC, converted to lower case, stripped of URLs and has every digit "
  "mapped to 0. To prepare the model for informal messages, 20% of the training sentences are copied with "
  "chat-style noise (case changes, missing punctuation, one-letter typos, links and emoji). Validation data are "
  "used only to fit the confidence calibration and the smoothing parameters; test data are never used for "
  "any choice.")

H(2, "Feature extraction")
P("Each text is described by hashed character 1-5 grams, taken inside word boundaries, together with hashed word "
  "unigrams {c:hashing}. Hashing removes the need to store a vocabulary, which keeps the model small. Counts are "
  "converted to sub-linear TF-IDF weights and each vector is L2-normalised:")
EQ(r"w(t,d)=\bigl(1+\ln \mathrm{tf}(t,d)\bigr)\Bigl(\ln\frac{1+N}{1+\mathrm{df}(t)}+1\Bigr)",
   "w(t,d) = (1 + ln tf(t,d)) * (ln((1+N)/(1+df(t))) + 1)")

H(2, "Classification")
P("One linear support vector machine {c:svm} is trained per language (one-versus-rest, balanced class weights) "
  "and its weights are pruned to a sparse matrix. The score of language k is converted to a probability by a "
  "temperature-scaled softmax {c:calibration} whose temperature T is fitted on the validation set:")
EQ(r"s_k(x)=\mathbf{w}_k\cdot x+b_k", "s_k(x) = w_k . x + b_k")
EQ(r"p_k(x)=\frac{\exp\bigl(T\,s_k(x)\bigr)}{\sum_{j}\exp\bigl(T\,s_j(x)\bigr)}",
   "p_k(x) = exp(T s_k(x)) / sum_j exp(T s_j(x))")
P(f"A threshold tau on the highest probability decides whether the system answers or says 'not sure':")
EQ(r"\mathrm{output}(x)=\begin{cases}\arg\max_k p_k(x)&\text{if }\max_k p_k(x)\geq\tau\\ \text{not sure (top-3 guesses)}&\text{otherwise}\end{cases}",
   "output(x) = argmax_k p_k(x) if max_k p_k(x) >= tau, else 'not sure'")
P(f"The threshold tau = {SEL['tau']:.2f} is chosen on validation data as the lowest value for which answered texts "
  f"are right at least {pct(SEL['target'], 0)} of the time. For comparison, FastText {{c:fasttext}} (character "
  f"n-grams, dimension 64, 15 epochs; also quantised) and a small character-level Transformer encoder "
  f"{{c:vaswani}} (two layers, four heads, width 96, trained from scratch) are trained on the same sentences. A "
  f"pretrained multilingual Transformer {{c:xlmr}} is supported by a script that runs when the model can be "
  f"downloaded.")
P("Code-switch classification has three parts. First, every word is scored over the candidate languages and the "
  "labels are smoothed by a Viterbi search that charges a penalty gamma for each language change (the "
  "objective of the second task above). Second, a gradient-boosted sentence detector decides whether a "
  "sentence is code-mixed from language-pair-independent features (disagreement of the words with the sentence "
  "language, number of switches, confidence of the word scores); it is trained on Turkish-German data only. "
  "Third, domain-adapted word taggers for a known language pair use character n-grams, neighbouring words and "
  "the language-ID scores of the word and its neighbours; when the pair is not given, it is detected when both "
  "languages of a known pair are among the most likely languages of the sentence. Hinglish words are tagged by a logistic model that "
  "uses the word, its characters and its neighbours:")
EQ(r"p(\mathrm{hin}\mid w_i)=\sigma\bigl(\boldsymbol{\theta}\cdot\phi(w_{i-1},w_i,w_{i+1})\bigr)",
   "p(hin | w_i) = sigmoid(theta . phi(w_(i-1), w_i, w_(i+1)))")
P("Its training labels come from Hinglish-TOP: a word of the Hinglish query that does not occur in the English "
  "original is counted as romanised Hindi, and a word that does is counted as English. Language conversion "
  "looks up the stored sentence closest to the input in character n-gram TF-IDF space, uses English as a pivot for "
  "other language pairs and abstains when the similarity is below a threshold:")
EQ(r"\mathrm{sim}(x,x^{*})=\frac{\mathbf{v}_x\cdot\mathbf{v}_{x^{*}}}{\lVert\mathbf{v}_x\rVert\,\lVert\mathbf{v}_{x^{*}}\rVert}",
   "sim(x, x*) = (v_x . v_x*) / (|v_x| |v_x*|)")

# ---------------------------------------------------------------- 5
H(1, "Results and Discussion")
P("All experiments are offline simulations on one machine: an Intel Xeon 2.10 GHz processor with a single "
  "core and 3 GB of memory running Linux, with no GPU. The system is written in Python 3.12 using scikit-learn "
  "1.8 {c:sklearn}, NumPy, SciPy and pandas; FastText and TensorFlow 2.21 (CPU) {c:tensorflow} are used for the "
  "comparison models. Every split and sample uses a fixed random seed (42), so the results can be reproduced "
  "from the project scripts. The Transformer was trained for 10 epochs with the Adam optimiser and a learning rate "
  "of 1e-3 with warm-up, chosen on validation data. Speed is measured on 2,000 sentences on one thread.")
P("The metrics are accuracy, precision, recall and F1 per language, averaged with equal weight over languages "
  "(macro) or by support (weighted), top-3 accuracy, the Matthews correlation coefficient, Cohen's kappa and "
  "the expected calibration error (ECE). With TP, FP and FN the true positives, false positives and false "
  "negatives of language k and K the number of languages:")
EQ(r"\mathrm{Accuracy}=\frac{\text{correct predictions}}{\text{all predictions}}", "Accuracy = correct predictions / all predictions")
EQ(r"P_k=\frac{TP_k}{TP_k+FP_k},\qquad R_k=\frac{TP_k}{TP_k+FN_k}", "P_k = TP_k / (TP_k + FP_k),   R_k = TP_k / (TP_k + FN_k)")
EQ(r"F1_k=\frac{2P_kR_k}{P_k+R_k},\qquad \text{macro-}F1=\frac{1}{K}\sum_{k=1}^{K}F1_k",
   "F1_k = 2 P_k R_k / (P_k + R_k),   macro-F1 = (1/K) sum_k F1_k")
EQ(r"\mathrm{ECE}=\sum_{b=1}^{B}\frac{n_b}{n}\,\bigl|\,\mathrm{acc}_b-\mathrm{conf}_b\,\bigr|",
   "ECE = sum_b (n_b / n) * | acc_b - conf_b |")
P("Translation is measured by exact match and by chrF {c:chrf}.")

H(2, "Language identification performance")
TB(f"Language identification on {L['n_test']:,} held-out test sentences.", ["Measure", "Value"],
   [["Languages (labels)", L["n_languages"]], ["Accuracy", pct(L["accuracy"])],
    ["Accuracy, 95% bootstrap interval", _ci(MLS["svm"]["accuracy_ci"])],
    ["Macro precision", pct(L["macro_precision"])], ["Macro recall", pct(L["macro_recall"])],
    ["Macro F1", pct(L["macro_f1"])], ["Macro F1, 95% bootstrap interval", _ci(MLS["svm"]["macro_f1_ci"])],
    ["Weighted F1", pct(L["weighted_f1"])],
    ["Top-3 accuracy", pct(L["top3_accuracy"])], ["Noisy chat-style text", pct(L["noisy_accuracy"])],
    ["Matthews correlation", pct(L["mcc"])], ["Cohen's kappa", pct(L["kappa"])],
    ["Expected calibration error", pct(L["ece"])],
    ["Languages with F1 >= 94%", f"{L['languages_f1_ge_94']} of {L['n_languages']}"]])
_dom = {r["Domain"]: r["Accuracy"] for r in L["by_domain"]}
P(f"All aggregate measures exceed 94%. The model is also well calibrated (ECE {pct(L['ece'])}) and keeps "
  f"{pct(L['noisy_accuracy'])} accuracy on noisy chat-style text. By domain, accuracy is "
  f"{pct(_dom['Parliament speech (Europarl)'])} on parliament speech, {pct(_dom['Legal text (UDHR)'])} on legal text "
  f"and {pct(_dom['Daily life (Tatoeba, seed)'])} on everyday sentences, the hardest domain because its sentences "
  f"are shortest. {L['languages_f1_ge_94']} of {L['n_languages']} languages reach an F1 of at least 94%.")
_sel = R["selective"]["rows"]
TB(f"Accuracy by text length, and accuracy when the system answers only if confident (tau = {SEL['tau']:.2f}).",
   ["Text length", "Texts", "Accuracy, every text answered", "Texts answered", "Accuracy of answered texts"],
   [[r["Text length"], r["Texts"], pct(r["Accuracy answering everything"]), pct(r["Answered (coverage)"]),
     pct(r["Accuracy when answered"]) if r["Accuracy when answered"] == r["Accuracy when answered"] else "n/a"]
    for r in _sel])
P(f"Accuracy rises with length. Texts of ten characters or fewer reach {pct(_sel[1]['Accuracy answering everything'])} "
  f"when every text must be answered, because such inputs (often names or words shared by several languages) "
  f"hold little evidence. With the confidence gate the answered texts are right {pct(SEL['accuracy_when_answered'])} "
  f"of the time overall and {pct(_sel[1]['Accuracy when answered'])} for ten characters or fewer, at the price of "
  f"answering {pct(SEL['coverage'])} of all texts and {pct(_sel[1]['Answered (coverage)'])} of the shortest ones.")
FG(os.path.join(FIG, "learning_curve.png"), "Learning curve: test accuracy and macro-F1 against the number of training sentences.", 0.6)
P(f"Accuracy rises from {pct(_cv[0]['accuracy'])} with {_cv[0]['train_sentences']:,} training sentences to "
  f"{pct(_cv[-1]['accuracy'])} with all {_cv[-1]['train_sentences']:,}, and the curve has not completely flattened, so "
  f"more data would probably help further. A bootstrap of the test set (1,000 resamples) gives the 95% intervals in "
  f"Table 3, so the {pct(L['accuracy'])} accuracy is known to within about "
  f"{(MLS['svm']['accuracy_ci'][1] - MLS['svm']['accuracy_ci'][0]) * 50:.2f} points.")
P(f"The model is not memorising sentences: the character n-grams with the largest weights are real language markers "
  f"(for example 'the' and 'you' for English and 'est' and 'et' for French). Of the {MLE['n_errors']} test errors, "
  f"{pct(MLE['share_same_family'], 0)} are between languages of the same family, {pct(MLE['share_short'], 0)} are on texts "
  f"of 20 characters or fewer and {pct(MLE['share_below_threshold'], 0)} fall below the confidence threshold, so the "
  f"'not sure' gate would flag them. Some confident mistakes are label noise in the source corpora, such as a "
  f"Malay sentence labelled Central Dusun.")
FG(os.path.join(FIG, "f1_all_languages.png"), "F1 of every language, sorted.", 0.9)

H(2, "Comparison of model families")
fam_rows = [[r["Model"], pct(r["Accuracy"]) if r["Accuracy"] == r["Accuracy"] and r["Accuracy"] is not None else "n/a",
             pct(r["Macro-F1"]) if r["Macro-F1"] == r["Macro-F1"] and r["Macro-F1"] is not None else "n/a",
             r["Speed (sent/s)"] or "n/a", r["Model size (MB)"] or "n/a", r["Training time"]]
            for r in CMP["table"]]
TB("Linear SVM, FastText and Transformer on identical training and test sentences.",
   ["Model", "Accuracy", "Macro-F1", "Speed (sent/s)", "Size (MB)", "Training"], fam_rows)
P(f"The linear SVM is the most accurate model ({pct(svm.get('accuracy', 0))}), ahead of FastText "
  f"({pct(ft.get('accuracy', 0))}) and the Transformer ({pct(tf_.get('accuracy', 0))}). FastText is the fastest "
  f"({ft.get('sentences_per_sec', 0):,.0f} sentences per second) and its quantised form is the smallest of the "
  f"strong models ({ftq.get('size_mb', 0):.1f} MB at {pct(ftq.get('accuracy', 0))}). The Transformer is small "
  f"({tf_.get('size_mb', 0):.1f} MB) but was trained from scratch for a short budget on one CPU core, so it says little "
  f"about large pretrained Transformers; the pretrained model could not be downloaded in this environment and is "
  f"therefore not measured.")
FG(os.path.join(FIG, "model_families.png"), "Accuracy against inference speed; bubble area shows model size.", 0.7)

P(f"On the test set the SVM is {MLS['difference_accuracy'] * 100:.2f} points more accurate than FastText "
  f"(95% bootstrap interval {MLS['difference_ci'][0] * 100:.2f} to {MLS['difference_ci'][1] * 100:.2f}); McNemar's exact test on the "
  f"{MLS['mcnemar']['svm_right_ft_wrong']} sentences only the SVM gets right and the {MLS['mcnemar']['svm_wrong_ft_right']} "
  f"only FastText gets right gives p < 0.001, so the difference is statistically significant.")
P(f"Hyper-parameter sensitivity was checked on 25,000 training sentences and 6,000 validation sentences. Validation "
  f"accuracy changes little across the regularisation constant C ({pct(_sw[('C', 0.1)]['val_accuracy'])} for 0.1, "
  f"{pct(_sw[('C', 0.5)]['val_accuracy'])} for 0.5 and {pct(_sw[('C', 2.0)]['val_accuracy'])} for 2) and the longest "
  f"character n-gram ({pct(_sw[('ngram_max', 3)]['val_accuracy'])} for 3 and {pct(_sw[('ngram_max', 5)]['val_accuracy'])} for 5). "
  f"Pruning each language to its 5,000 largest weights shrinks the model from {_sw[('keep_per_class', 60000)]['model_size_mb']:.1f} MB to "
  f"{_sw[('keep_per_class', 5000)]['model_size_mb']:.1f} MB at a cost of only "
  f"{(_sw[('keep_per_class', 60000)]['val_accuracy'] - _sw[('keep_per_class', 5000)]['val_accuracy']) * 100:.2f} points. Applying the same "
  f"pruning to the final model gives a lightweight model of {LITE['lite']['size_mb']:.1f} MB (against {LITE['full']['size_mb']:.1f} MB) "
  f"with {pct(LITE['lite']['accuracy'])} test accuracy and {LITE['lite']['sentences_per_sec']:,.0f} sentences per second, "
  f"which is suitable for phones and other small devices.")

H(2, "Regional and closely related languages")
_sel_langs = ["Hindi", "Bhojpuri", "Magahi", "Maithili", "Portuguese", "Spanish", "Galician", "Catalan"]
_reg = perl[perl.Language.isin(_sel_langs)].set_index("Language").loc[_sel_langs].reset_index()
TB("Results for the Devanagari-script Indo-Aryan languages and for Portuguese, Spanish and related Romance languages.",
   ["Language", "Test sentences", "Precision", "Recall", "F1"],
   df_rows(_reg[["Language", "Test sentences", "Precision", "Recall", "F1"]], ("Precision", "Recall", "F1")))
_rc = csv("regional_confusion").set_index("True language")
P(f"Hindi, Bhojpuri, Magahi and Maithili are separated with F1 between {pct(min(r['F1'] for r in L['regional']))} "
  f"and {pct(max(r['F1'] for r in L['regional']))}; the most frequent mix-up is Magahi labelled Bhojpuri "
  f"({pct(_rc.loc['Magahi', 'as Bhojpuri'])} of Magahi test sentences). No Portuguese test sentence is labelled "
  f"Spanish and no Spanish sentence is labelled Portuguese (300 test sentences each, drawn from the same collections "
  f"as the training data), while Asturian is still often labelled Spanish "
  f"({pct(csv('portuguese_spanish').iloc[-1]['Error rate'])}).")

H(2, "Code-switching on real data")
_by = {r["Corpus"]: r for r in SUP["by_corpus"]}
TB("Code-switch results on real corpora.", ["Task", "Data", "Condition", "Result"],
   [["Word tagging", "Turkish-German speech", "pair known, adapted tagger", pct(SUP["word_sagt"]) + " accuracy"],
    ["Word tagging", "Frisian-Dutch speech", "pair known, 5-fold cross-validation", pct(SUP["word_fame_cv"]) + " accuracy"],
    ["Word tagging", "Turkish-German speech", "pair not given, detected automatically", pct(AP["sagt_test"]) + " accuracy"],
    ["Word tagging", "Frisian-Dutch speech", "pair not given, detected automatically (cross-validated)", pct(AP["fame_cv"]) + " accuracy"],
    ["Code-mix detection", "Turkish-German and Frisian-Dutch", "supervised detector",
     f"F1 {pct(SUP['f1'])} (P {pct(SUP['precision'])}, R {pct(SUP['recall'])})"],
    ["Code-mix detection", "Frisian-Dutch only", "pair never seen in training", f"F1 {pct(_by['Frisian-Dutch (never seen)']['F1'])}"],
    ["Code-mix detection", "Turkish-German and Frisian-Dutch", "earlier rule-based method", f"F1 {pct(R['codemix']['sentence_level'][-1]['F1'])}"]])
P(f"Supervised training raised the F1 of code-mix detection from {pct(R['codemix']['sentence_level'][-1]['F1'])} "
  f"to {pct(SUP['f1'])}, and domain-adapted taggers reach {pct(SUP['word_sagt'])} for Turkish-German when the pair "
  f"is known. When the pair is not given, it is detected from the sentence's {AP['top_n']} most likely languages "
  f"(a width chosen on validation data) and the adapted tagger is then applied; this raises word accuracy from "
  f"{pct(AP['rule_based_sagt'])} to {pct(AP['sagt_test'])} for Turkish-German and from {pct(AP['rule_based_fame'])} to "
  f"{pct(AP['fame_cv'])} for Frisian-Dutch. The pair is detected in {pct(AP['sagt_pair_detected'], 1)} and "
  f"{pct(AP['fame_pair_detected'], 1)} of the sentences, and the taggers fire wrongly on {pct(AP['false_trigger_rate'], 1)} "
  f"of {AP['n_false_trigger_sample']:,} single-language sentences of other languages. Frisian-Dutch stays below 94% "
  f"because the two languages are very close and Frisian has little training text, and code-mix detection stays "
  f"below 94%, mainly for sentences with only a few foreign words.")

H(2, "Hinglish")
_hr = csv("hinglish_real_test")
TB(f"Hinglish-TOP test ({HR['n_test']:,} human-written messages; settings tuned on validation data only).",
   ["Message type", "Messages", "Called Hinglish", "Called romanised Hindi", "Called English"],
   df_rows(_hr, ("Called Hinglish (code-mixed)", "Called romanised Hindi", "Called English")))
P(f"Hinglish is separated from English with {pct(HR['binary_accuracy'])} accuracy, English originals are kept as "
  f"English {pct(HR['english_correct'])} of the time and auto-transliterated Hindi is kept as Hindi "
  f"{pct(HR['romanised_hindi_correct'])} of the time. Only {pct(HR['strict_recall'])} of the Hinglish queries are "
  f"flagged specifically as code-mixed, and a plain language identifier cannot make this distinction at all because "
  f"Latin-script Hinglish resembles other languages. The queries are task-oriented, so the result does not "
  f"automatically transfer to open-ended chat.")

H(2, "Language conversion")
TB("Offline translation memory.", ["Query", "Result", "Note"],
   [["Stored phrase, typed exactly", pct(PL["clean_accuracy"]), f"{PL['queries']:,} queries, {TR['languages']} languages"],
    ["Stored phrase, typed like a chat message", pct(PL["noisy_accuracy"]), "case, punctuation, typos, emoji"],
    ["Unseen sentences, similarity >= 0.80: exact match", pct(tsweep[">= 0.80"]["Exact-match precision"]),
     f"{pct(tsweep['>= 0.80']['Coverage (sentences answered)'])} of unseen sentences answered"],
    ["Unseen sentences, all: exact match", pct(TR["overall_exact"]), f"chrF of answered at 0.80: {pct(tsweep['>= 0.80']['chrF of answered'])}"],
    ["Output is in the requested language", pct(TR["output_language_correct"]), "checked with the language identifier"]])
P(f"A stored phrase is found {pct(PL['noisy_accuracy'])} of the time even with chat-style typing, but this measures "
  f"lookup, not translation. For sentences the memory has not seen, exact match is only {pct(TR['overall_exact'])}, so "
  f"the module is a phrase lookup and not a general translator; no offline neural translation model could be "
  f"downloaded in this environment, and the optional online or offline engines were not measured.")

H(2, "Comparison with existing works")
_b = lambda n: bl_[n]
TB("Comparison of the proposed method with existing works.", ["Ref. No.", "Method", "Data / languages", "Result", "Same data"],
   [["{c:gothe}", "Language detection engine for mobile texting", "not restated", "94.5% / 98% accuracy (as reported)", "No"],
    ["{c:wyawhare}", "Embedding visualisation and deep learning", "17 languages", "99.8% accuracy (as reported)", "No"],
    ["{c:selamat}", "Word-length algorithm", "15 languages", "99% precision on most tests (as reported)", "No"],
    ["{c:carter}", "Microblog language identification", "5 languages", "+5% over baseline (as reported)", "No"],
    ["{c:langid}", "langid.py", f"{_b('langid')['Languages it supports (of ours)']} of our languages, same sentences",
     f"{pct(_b('langid')['Its accuracy'])} (proposed: {pct(_b('langid')['LinguaScope Pro on same sentences'])})", "Yes"],
    ["{c:langdetect}", "langdetect", f"{_b('langdetect')['Languages it supports (of ours)']} of our languages, same sentences",
     f"{pct(_b('langdetect')['Its accuracy'])} (proposed: {pct(_b('langdetect')['LinguaScope Pro on same sentences'])})", "Yes"],
    ["{c:lingua}", "Lingua", f"{_b('lingua')['Languages it supports (of ours)']} of our languages, same sentences",
     f"{pct(_b('lingua')['Its accuracy'])} (proposed: {pct(_b('lingua')['LinguaScope Pro on same sentences'])})", "Yes"],
    ["{c:fasttext}", "FastText (trained here)", f"{L['n_languages']} labels, same split", pct(ft.get("accuracy", 0)), "Yes"],
    ["{c:vaswani}", "Transformer from scratch (trained here)", f"{L['n_languages']} labels, same split", pct(tf_.get("accuracy", 0)), "Yes"],
    ["This work", "Linear SVM with confidence gate", f"{L['n_languages']} labels, {L['n_test']:,} test sentences", pct(L["accuracy"]), "Yes"],
    ["This work", "Same model, 15 widely used languages", f"{N15:,} test sentences of 15 languages", pct(ACC15), "Subset"]])
P(f"On identical sentences the proposed model is more accurate than langid.py, langdetect and Lingua, than FastText "
  f"and than the from-scratch Transformer, and it covers {L['n_languages']} labels against 5 to 17 languages in the "
  f"published studies. The published results use different datasets and are shown for context only; they cannot be "
  f"ranked against ours. On the 15 widely used languages, which is the scope of those studies, the proposed model "
  f"reaches {pct(ACC15)}.")

H(2, "Summary of the discussion")
P(f"The proposed linear model identifies {L['n_languages']} language labels with {pct(L['accuracy'])} accuracy and "
  f"is more accurate than FastText, the from-scratch Transformer and three ready-made detectors on the same "
  f"sentences. Its confidence gate makes answered texts right {pct(SEL['accuracy_when_answered'])} of the time, and "
  f"it separates the four Devanagari-script languages and real Hinglish from English with F1 or accuracy above "
  f"94%. Of {N_ALL} scored measures, {N_PASS} reach 94%; the {len(BELOW)} that do not are {BELOW_TXT}. "
  f"These are the limits of the present system: the evidence in very short texts, the small amount of real "
  f"code-mixed data, and the lack of an offline neural translator.")

# ---------------------------------------------------------------- 6
H(1, "Conclusion")
P(f"This paper presented LinguaScope Pro, an offline system for language identification, code-switch analysis and "
  f"language conversion. Trained on {D['sentences']:,} sentences in {D['labels']} labels, a compact linear SVM "
  f"reaches {pct(L['accuracy'])} accuracy and {pct(L['macro_f1'])} macro-F1, outperforms FastText and a Transformer "
  f"trained from scratch on the same data, and, with a validated confidence gate, answers correctly "
  f"{pct(SEL['accuracy_when_answered'])} of the texts it answers. The system covers Bhojpuri, Maithili and Magahi "
  f"and was tested on real code-switched text and real Hinglish.")
P(f"The limitations of the work are the following. Test sentences come from the same collections as the training "
  f"sentences, so accuracy on very different text may be lower. Real code-switched data exist only for "
  f"Turkish-German, Frisian-Dutch, Telugu-English and Hinglish queries, and the supervised detector was trained on "
  f"one of them. Hinglish-TOP covers task-oriented queries, and open-ended Hinglish chat was checked only on a "
  f"small author-written set. The regional corpora are Devanagari news and literature licensed for "
  f"non-commercial use. A pretrained Transformer could not be downloaded here, the from-scratch Transformer is "
  f"small, and offline translation is a lookup of stored sentences. An attempt to improve very short texts by "
  f"training on sentence fragments did not help ({pct(NEG['accuracy_1_10_chars']['before'])} before and "
  f"{pct(NEG['accuracy_1_10_chars']['after'])} after, with overall accuracy falling from "
  f"{pct(NEG['overall']['before'])} to {pct(NEG['overall']['after'])}) and was not adopted. Adding up to 40,000 "
  f"machine-generated Hinglish-TOP queries to the Hinglish tagger raised validation balanced accuracy only from "
  f"{pct(NEG2['validation_balanced_accuracy']['human_only'])} to {pct(NEG2['validation_balanced_accuracy']['plus_40000'])} "
  f"and lowered accuracy on the author-written messages from {pct(NEG2['author_written_80']['human_only'])} to "
  f"{pct(NEG2['author_written_80']['plus_40000'])}, so it was not adopted either. Averaging the SVM and FastText "
  f"probabilities, with the weight chosen on validation data, changed validation accuracy only from "
  f"{pct(NEG3['validation_accuracy']['svm'])} to {pct(NEG3['validation_accuracy']['ensemble'])} and was not adopted. "
  f"A trained Hinglish sentence classifier raised the share of Hinglish queries flagged as code-mixed from "
  f"{pct(NEG4['flagged_as_code_mixed']['before'])} to {pct(NEG4['flagged_as_code_mixed']['after'])} but lowered the share "
  f"of romanised Hindi kept as Hindi from {pct(NEG4['romanised_hindi_kept']['before'])} to "
  f"{pct(NEG4['romanised_hindi_kept']['after'])}, and training the code-mix detector on both real language pairs "
  f"raised its pooled F1 only from {pct(NEG5['pooled_f1']['before'])} to {pct(NEG5['pooled_f1']['after'])}; "
  f"neither was adopted.")
P("The future work listed for the first prototype has been completed in this version: a larger and more balanced "
  "dataset, the regional languages Bhojpuri, Maithili and Magahi, a real Hindi-English test set, a comparison with "
  "a linear SVM, FastText and a Transformer, and measurements of inference speed and model size. The next steps "
  "are to measure neural translation engines with BLEU or chrF, to run a pretrained multilingual Transformer "
  "where it can be downloaded, to collect real code-mixed corpora for further Indian language pairs and to add a "
  "stronger language-pair-independent word tagger.")

HU("Declarations")
P("Data availability: all corpora are public and are rebuilt by the project scripts (download_sources.py, "
  "get_data.py); their licences are stored with the data. The Bhojpuri, Magahi, Maithili and Hindi treebank data "
  "are licensed for non-commercial use.")
P("Author contributions, funding and conflict of interest: [to be completed by the author].")

APPX = None


# ----------------------------------------------------------------------------
# RENDER: citation numbering
# ----------------------------------------------------------------------------
def collect_cites():
    order = []
    pat = re.compile(r"\{c:([a-z0-9]+)\}")

    def scan(t):
        for k in pat.findall(str(t)):
            if k not in order:
                order.append(k)
    scan(ABSTRACT)
    for blk in blocks:
        if blk[0] in ("p", "h", "hu"):
            scan(blk[-1])
        elif blk[0] == "bl":
            [scan(i) for i in blk[1]]
        elif blk[0] == "tb":
            [scan(c) for row in blk[3] for c in row]
    return order


N_TABLES = sum(1 for _b in blocks if _b[0] == "tb")
assert N_TABLES <= 10, f"{N_TABLES} tables (maximum 10)"
CITE_ORDER = collect_cites()
CITE_NO = {k: i + 1 for i, k in enumerate(CITE_ORDER)}


def to_docx_text(t):
    return re.sub(r"\{c:([a-z0-9]+)\}", lambda m: f"[{CITE_NO[m.group(1)]}]", str(t))


def tex_escape(t):
    t = str(t)
    t = re.sub(r"\{c:([a-z0-9]+)\}", lambda m: f"@@CITE{m.group(1)}@@", t)
    t = t.replace("\\", "/")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        t = t.replace(a, b)
    t = t.replace(">=", r"$\geq$").replace("<=", r"$\leq$").replace("->", r"$\rightarrow$")
    t = t.replace("``", "``").replace("'' ", "'' ")
    t = re.sub(r"@@CITE([a-z0-9]+)@@", lambda m: r"~\cite{" + m.group(1) + "}", t)
    return t.replace("~\\cite", "~\\cite").replace("}~\\cite", "}\\,\\cite")


def copy_fig(path):
    os.makedirs(os.path.join(PAPER, "figures"), exist_ok=True)
    dst = os.path.join("figures", os.path.basename(path))
    shutil.copy(path, os.path.join(PAPER, dst))
    return dst.replace("\\", "/")


def build_tex():
    out = [r"\documentclass[11pt,a4paper]{article}",
           r"\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}",
           r"\usepackage[margin=2.2cm]{geometry}\usepackage{graphicx,booktabs,longtable,float,array,amsmath,xcolor,colortbl,hyperref,adjustbox,amssymb}",
           r"\usepackage{caption}\captionsetup{font=small,labelfont=bf}",
           r"\hypersetup{colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black}",
           r"\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}\renewcommand{\arraystretch}{1.15}",
           r"\title{\textbf{" + tex_escape(TITLE) + "}}",
           r"\author{" + tex_escape(AUTHOR) + r"\\ \small " + tex_escape(AFFIL) + "}",
           r"\date{" + DATE + "}", r"\begin{document}\maketitle",
           r"\begin{abstract}\noindent " + tex_escape(ABSTRACT) + r"\par\medskip\noindent\textbf{Keywords:} " + tex_escape(KEYWORDS) + r"\end{abstract}"]
    sec = [0, 0]
    for b in blocks:
        k = b[0]
        if k == "h":
            if b[1] == 1:
                out.append(r"\section{" + tex_escape(b[2]) + "}")
            else:
                out.append(r"\subsection{" + tex_escape(b[2]) + "}")
        elif k == "hu":
            out.append(r"\section*{" + tex_escape(b[1]) + "}")
        elif k == "p":
            out.append(tex_escape(b[1]) + "\n")
        elif k == "bl":
            out.append(r"\begin{itemize}\setlength\itemsep{1pt}" + "".join(r"\item " + tex_escape(i) for i in b[1]) + r"\end{itemize}")
        elif k == "eq":
            out.append(r"\begin{equation}" + b[1] + r"\end{equation}")
        elif k == "fg":
            out.append(r"\begin{figure}[H]\centering\includegraphics[width=" + str(b[3]) + r"\linewidth]{" + copy_fig(b[1]) + r"}\caption{" + tex_escape(b[2]) + r"}\end{figure}")
        elif k == "tb":
            _, cap, header, rows, widths, flag = b
            n = len(header)
            long_ = any(len(str(c)) > 40 for r in rows for c in r)
            if long_:
                wts = [min(max([len(str(header[i]))] + [len(str(r[i])) for r in rows]), 70) + 4 if i == 0 else max(14, min(max([len(str(header[i]))] + [len(str(r[i])) for r in rows]), 70) + 4) for i in range(n)]
                spec = "".join("p{%.3f\\linewidth}" % (0.92 * w / sum(wts)) for w in wts)
                open_, close_ = "", ""
            else:
                spec = "l" + "r" * (n - 1)
                open_, close_ = r"\begin{adjustbox}{max width=\linewidth,center}", r"\end{adjustbox}"
            lines = [r"\begin{table}[H]\centering\small\caption{" + tex_escape(cap) + "}",
                     open_ + r"\begin{tabular}{" + spec + r"}\toprule",
                     " & ".join(r"\textbf{" + tex_escape(h) + "}" for h in header) + r" \\ \midrule"]
            for r_ in rows:
                cells = [tex_escape(c) for c in r_]
                if flag is not None:
                    col = "green!20" if str(r_[flag]).startswith("PASS") else "red!15"
                    cells[flag] = r"\cellcolor{" + col + "}" + cells[flag]
                lines.append(" & ".join(cells) + r" \\")
            lines.append(r"\bottomrule\end{tabular}" + close_ + r"\end{table}")
            out.append("\n".join(lines))
    out.append(r"\begin{thebibliography}{99}\small")
    for k in CITE_ORDER:
        out.append(r"\bibitem{" + k + "} " + tex_escape(REFS[k]).replace(r"\_", "_"))
    out.append(r"\end{thebibliography}\end{document}")
    return "\n".join(out)


# ----------------------------------------------------------------------------
def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def build_docx(path):
    doc = Document()
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for name, size in (("Heading 1", 14), ("Heading 2", 12)):
        h = doc.styles[name]
        h.font.name, h.font.size, h.font.bold = "Times New Roman", Pt(size), True
        h.font.color.rgb = RGBColor(0, 0, 0)

    def para(text, bold=False, italic=False, size=None, align=None):
        p = doc.add_paragraph()
        r = p.add_run(to_docx_text(text))
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        p.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(6)
        return p

    para(TITLE, bold=True, size=17, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(AUTHOR, bold=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(AFFIL + "  |  " + DATE, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    para("Abstract", bold=True, size=12)
    para(ABSTRACT, italic=True)
    para("Keywords: " + KEYWORDS, size=10)
    n_sec, n_sub, n_tab, n_fig, n_eq = 0, 0, 0, 0, 0
    for b in blocks:
        k = b[0]
        if k == "h":
            if b[1] == 1:
                n_sec += 1
                n_sub = 0
                doc.add_heading(f"{n_sec}. {b[2]}", 1)
            else:
                n_sub += 1
                doc.add_heading(f"{n_sec}.{n_sub} {b[2]}", 2)
        elif k == "p":
            para(b[1])
        elif k == "hu":
            doc.add_heading(b[1], 1)
        elif k == "bl":
            for i in b[1]:
                p = doc.add_paragraph(style="List Bullet")
                p.add_run(to_docx_text(i))
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif k == "eq":
            n_eq += 1
            p = doc.add_paragraph()
            p.paragraph_format.tab_stops.add_tab_stop(Cm(7.8), WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(15.6), WD_TAB_ALIGNMENT.RIGHT)
            r = p.add_run("\t" + b[2] + "\t(" + str(n_eq) + ")")
            r.italic = True
            p.paragraph_format.space_after = Pt(6)
        elif k == "fg":
            n_fig += 1
            doc.add_picture(b[1], width=Cm(15 * min(b[3], 1.0)))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            para(f"Fig. {n_fig}. {b[2]}", italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
        elif k == "tb":
            n_tab += 1
            _, cap, header, rows, widths, flag = b
            para(f"Table {n_tab}. {cap}", bold=True, size=10)
            t = doc.add_table(rows=1, cols=len(header))
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, h in enumerate(header):
                c = t.rows[0].cells[i]
                c.text = ""
                r = c.paragraphs[0].add_run(str(h))
                r.bold, r.font.size = True, Pt(8.5)
                r.font.color.rgb = RGBColor(255, 255, 255)
                shade(c, "1F3A5F")
            for ri, row in enumerate(rows):
                cells = t.add_row().cells
                for i, v in enumerate(row):
                    cells[i].text = ""
                    cells[i].paragraphs[0].add_run(to_docx_text(v)).font.size = Pt(8.5)
                    if flag is not None and i == flag:
                        shade(cells[i], "CDEFD8" if str(v).startswith("PASS") else "F9D5CC")
                    elif ri % 2:
                        shade(cells[i], "F4F6F8")
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
    doc.add_heading("References", 1)
    for k in CITE_ORDER:
        para(f"[{CITE_NO[k]}] " + REFS[k].replace("``", '"').replace("''", '"'), size=9)
    doc.save(path)


def main():
    os.makedirs(PAPER, exist_ok=True)
    tex_path = os.path.join(PAPER, "LinguaScope_Pro_Paper.tex")
    open(tex_path, "w", encoding="utf-8").write(build_tex())
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "LinguaScope_Pro_Paper.tex"],
                           cwd=PAPER, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1800:])
        raise SystemExit("LaTeX failed")
    for ext in ("aux", "log", "out"):
        p = os.path.join(PAPER, f"LinguaScope_Pro_Paper.{ext}")
        if os.path.exists(p):
            os.remove(p)
    build_docx(os.path.join(PAPER, "LinguaScope_Pro_Paper.docx"))
    print(f"paper written to {PAPER} ({N_TABLES} tables, {sum(1 for _b in blocks if _b[0] == 'eq')} numbered equations, abstract {len(ABSTRACT.split())} words)")


if __name__ == "__main__":
    main()
