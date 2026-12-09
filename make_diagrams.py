"""Create the architecture / flow diagrams (PNG) used in the slides and report.
    python make_diagrams.py        -> outputs/diagrams/*.png   (needs Graphviz 'dot')"""
import os
import pandas as pd
from graphviz import Digraph

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs", "diagrams")
NAVY, TEAL, ORANGE, SAND, LILAC = "#1F3A5F", "#2A9D8F", "#E76F51", "#F6E7C8", "#DCD6F7"


def base(name, rankdir="LR", dpi="200"):
    g = Digraph(name, format="png")
    g.attr(rankdir=rankdir, dpi=dpi, fontname="Helvetica", pad="0.3", nodesep="0.45", ranksep="0.7")
    g.attr("node", shape="box", style="rounded,filled", fontname="Helvetica", fontsize="15",
           color=NAVY, fillcolor="white", penwidth="1.6", margin="0.22,0.14")
    g.attr("edge", color=NAVY, penwidth="1.6", arrowsize="0.9", fontname="Helvetica", fontsize="12")
    return g


def save(g, name):
    os.makedirs(OUT, exist_ok=True)
    g.render(os.path.join(OUT, name), cleanup=True)


def stats():
    d = pd.read_csv(os.path.join(BASE, "data", "language_dataset.csv"), usecols=["label", "script"])
    p = sum(1 for _ in open(os.path.join(BASE, "data", "parallel_corpus.csv"), encoding="utf-8")) - 1
    c = sum(1 for _ in open(os.path.join(BASE, "data", "codeswitch_real.csv"), encoding="utf-8")) - 1
    return len(d), d.label.nunique(), p, c


def architecture():
    n, L, p, c = stats()
    g = base("architecture", "TB")
    with g.subgraph(name="cluster_ui") as s:
        s.attr(label="User layer", style="rounded,filled", fillcolor="#EAF4F2", color=TEAL, fontsize="16", fontname="Helvetica-Bold")
        s.node("app", "Streamlit web app\n(20+ pages)", fillcolor="white")
        s.node("cli", "Python API / CLI\n(linguascope.py)", fillcolor="white")
    with g.subgraph(name="cluster_core") as s:
        s.attr(label="Intelligence layer (offline)", style="rounded,filled", fillcolor="#EEF1F7", color=NAVY, fontsize="16", fontname="Helvetica-Bold")
        s.node("lid", f"Language identification\n{L} languages | hashed char n-grams\n+ linear SVM + calibrated confidence", fillcolor=SAND)
        s.node("cm", "Code-switch analyzer\nword-level tags + Viterbi smoothing\n+ Hinglish tagger", fillcolor=SAND)
        s.node("tr", "Language conversion\ntranslation memory + word gloss\n+ optional neural engines", fillcolor=SAND)
    with g.subgraph(name="cluster_data") as s:
        s.attr(label="Data layer", style="rounded,filled", fillcolor="#FDF0EB", color=ORANGE, fontsize="16", fontname="Helvetica-Bold")
        s.node("d1", f"language_dataset.csv\n{n:,} sentences", fillcolor="white")
        s.node("d2", f"parallel_corpus.csv\n{p:,} translation pairs", fillcolor="white")
        s.node("d3", f"codeswitch_real.csv\n{c:,} real mixed sentences", fillcolor="white")
    g.node("eval", "evaluate.py\ntables | charts | scorecard", fillcolor=LILAC)
    for a in ("app", "cli"):
        for b in ("lid", "cm", "tr"):
            g.edge(a, b, color="#9AA5B1")
    g.edge("lid", "cm"); g.edge("lid", "tr", label="source language")
    g.edge("d1", "lid"); g.edge("d2", "tr"); g.edge("d3", "cm", label="tuning / test")
    g.edge("lid", "eval", style="dashed"); g.edge("cm", "eval", style="dashed"); g.edge("tr", "eval", style="dashed")
    save(g, "01_system_architecture")


def data_pipeline():
    g = base("data", "LR")
    g.node("s1", "Tatoeba (LASER)\n112 languages\ndaily-life sentences", fillcolor=SAND)
    g.node("s2", "Europarl\n11 languages\nformal speech", fillcolor=SAND)
    g.node("s3", "UDHR + Bible\nlegal / religious", fillcolor=SAND)
    g.node("s4", "Project seed\ndaily sentences", fillcolor=SAND)
    g.node("s5", "UD SAGT / FAME / TECT\nREAL code-switched text", fillcolor="#FBD9CF")
    g.node("b", "lid_data.py\nclean | de-duplicate\nremove ambiguous | merge varieties\nstratified split 80/10/10", fillcolor=LILAC)
    g.node("o1", "language_dataset.csv", fillcolor="white")
    g.node("o2", "parallel_corpus.csv", fillcolor="white")
    g.node("o3", "codeswitch_real.csv\ncodeswitch_tokens.csv", fillcolor="white")
    g.node("aug", "Noise augmentation\n(case, typos, links, emoji)", fillcolor=LILAC)
    g.node("t", "train.py\n103 one-vs-rest SVMs\ncalibration on validation", fillcolor=TEAL, fontcolor="white")
    g.node("m", "model.joblib", fillcolor="white")
    for s in ("s1", "s2", "s3", "s4", "s5"):
        g.edge(s, "b")
    g.edge("b", "o1"); g.edge("b", "o2"); g.edge("b", "o3")
    g.edge("o1", "aug"); g.edge("aug", "t"); g.edge("t", "m")
    save(g, "02_data_pipeline")


def detection_flow():
    g = base("flow", "TB")
    g.node("in", "User text / message", fillcolor=SAND)
    g.node("pre", "Normalise\n(NFKC, lowercase, URLs, numbers)")
    g.node("feat", "Hashed features\nchar 1-5 grams + words\nTF-IDF")
    g.node("svm", "103 linear SVM scores\n+ calibrated softmax")
    g.node("res", "Language | confidence | top-3", fillcolor=TEAL, fontcolor="white")
    g.node("cand", "Top-3 candidate languages")
    g.node("tok", "Score every word\nover the candidates")
    g.node("vit", "Viterbi smoothing\n(penalty per language switch)")
    g.node("hing", "Hinglish branch\nromanised Hindi vs English", fillcolor=SAND)
    g.node("out", "Word tags | shares | switches\ncode-mixed? yes / no", fillcolor=TEAL, fontcolor="white")
    g.edge("in", "pre"); g.edge("pre", "feat"); g.edge("feat", "svm"); g.edge("svm", "res")
    g.edge("svm", "cand"); g.edge("cand", "tok"); g.edge("tok", "vit"); g.edge("vit", "out")
    g.edge("cand", "hing", label="Latin Hindi words"); g.edge("hing", "vit")
    save(g, "03_detection_and_codemix_flow")


def translation_flow():
    g = base("trans", "TB")
    g.node("in", "Text + target language", fillcolor=SAND)
    g.node("det", "Detect source language\n(if not given)")
    g.node("tm", "Translation memory\nnearest aligned sentence\n(char n-gram cosine)")
    g.node("th", "Similarity >= threshold?", shape="diamond", fillcolor=LILAC)
    g.node("ok", "Translation + confidence", fillcolor=TEAL, fontcolor="white")
    g.node("eng", "Optional neural engine\n(deep-translator / Argos)")
    g.node("gl", "Word-by-word gloss\n(clearly labelled)", fillcolor=SAND)
    g.node("no", "Honest 'no reliable\ntranslation' message", fillcolor="#FBD9CF")
    g.node("piv", "Pivot through English\nfor non-English pairs", fillcolor=SAND)
    g.edge("in", "det"); g.edge("det", "piv"); g.edge("piv", "tm"); g.edge("tm", "th")
    g.edge("th", "ok", label="yes"); g.edge("th", "eng", label="no")
    g.edge("eng", "ok", label="available"); g.edge("eng", "gl", label="not installed")
    g.edge("gl", "no", style="dashed", label="target not English")
    save(g, "04_translation_flow")


def methodology_pipeline():
    """One diagram of the complete methodology (used in Section 4 of the paper)."""
    n, L, p, c = stats()
    g = base("method", "TB")
    g.attr(nodesep="0.35", ranksep="0.5")

    def cluster(name, label, fill, color):
        sub = Digraph(name="cluster_" + name)
        sub.attr(label=label, style="rounded,filled", fillcolor=fill, color=color, fontsize="15",
                 fontname="Helvetica-Bold", labeljust="l")
        return sub

    s1 = cluster("data", "4.1 Dataset", "#FDF0EB", ORANGE)
    s1.node("src", f"Public corpora: Tatoeba, Europarl, UDHR, Bible,\nIIT-BHU regional, UD Hindi, real code-switched\ncorpora, Hinglish-TOP ({n:,} sentences, {L} labels)", fillcolor="white")
    s1.node("clean", "De-duplicate | remove ambiguous | merge close varieties\ncap 3,000 per language | stratified 80/10/10 split", fillcolor="white")
    s1.edge("src", "clean")
    g.subgraph(s1)
    s2 = cluster("pre", "4.2 Preprocessing", "#EEF1F7", NAVY)
    s2.node("norm", "Unicode NFKC | lower-case | remove URLs | digits -> 0", fillcolor="white")
    s2.node("noise", "Noise augmentation of 20% of training text\n(case, punctuation, typos, links, emoji)", fillcolor="white")
    s2.edge("norm", "noise")
    g.subgraph(s2)
    s3 = cluster("feat", "4.3 Feature extraction", "#EAF4F2", TEAL)
    s3.node("hash", "Hashed character 1-5 grams (word-bounded) + word unigrams", fillcolor="white")
    s3.node("tfidf", "Sub-linear TF-IDF weighting | L2 normalisation", fillcolor="white")
    s3.edge("hash", "tfidf")
    g.subgraph(s3)
    s4 = cluster("cls", "4.4 Classification", "#F6E7C8", NAVY)
    s4.node("svm", f"One linear SVM per language ({L} models)\npruned sparse weights", fillcolor="white")
    s4.node("cal", "Temperature-scaled softmax -> confidence", fillcolor="white")
    s4.node("gate", "Confidence >= threshold?", shape="diamond", fillcolor=LILAC)
    s4.node("ans", "Language + confidence", fillcolor=TEAL, fontcolor="white")
    s4.node("uns", "'Not sure' + top-3 guesses", fillcolor="#FBD9CF")
    s4.edge("svm", "cal"); s4.edge("cal", "gate")
    s4.edge("gate", "ans", label="yes"); s4.edge("gate", "uns", label="no")
    g.subgraph(s4)
    g.node("cs", "Code-switch analysis\nword scores + Viterbi | supervised mix detector\ndomain-adapted taggers | Hinglish tagger", fillcolor=SAND)
    g.node("tm", "Language conversion\nnearest stored sentence | English pivot | abstain if unsure", fillcolor=SAND)
    g.node("ev", "Evaluation on held-out test data\naccuracy | macro-F1 | speed | size | scorecard", fillcolor=LILAC)
    g.edge("clean", "norm"); g.edge("noise", "hash"); g.edge("tfidf", "svm")
    g.edge("ans", "cs"); g.edge("ans", "tm")
    g.edge("cs", "ev"); g.edge("tm", "ev"); g.edge("uns", "ev", style="dashed")
    save(g, "06_methodology_pipeline")


def eval_flow():
    g = base("eval", "LR")
    g.node("t", "Held-out test split\n(never used for training)", fillcolor=SAND)
    for k, v in {"a": "Language-ID metrics\nacc | P | R | F1 | MCC | kappa", "b": "Other detectors\nlangdetect | langid | lingua",
                 "c": "Real code-switched\nword + sentence level", "d": "Translation memory\ncoverage vs precision"}.items():
        g.node(k, v)
        g.edge("t", k)
    g.node("s", "Scorecard vs 94% goal\n(PASS / BELOW)", fillcolor=TEAL, fontcolor="white")
    g.node("r", "results.json | tables (CSV+PNG)\ncharts | Word report", fillcolor=LILAC)
    for k in "abcd":
        g.edge(k, "s")
    g.edge("s", "r")
    save(g, "05_evaluation_pipeline")


if __name__ == "__main__":
    for f in (architecture, data_pipeline, detection_flow, translation_flow, eval_flow, methodology_pipeline):
        f()
    print("diagrams written to", OUT)
