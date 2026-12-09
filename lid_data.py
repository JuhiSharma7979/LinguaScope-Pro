"""
Dataset construction for LinguaScope Pro.

Builds, from the raw corpora in ``data/raw``:

  data/language_dataset.csv     monolingual sentences, 100+ languages
  data/parallel_corpus.csv      sentence pairs (language <-> English) for translation
  data/codeswitch_real.csv      REAL code-switched sentences (Turkish-German,
                                Frisian-Dutch, Telugu-English)
  data/codeswitch_tokens.csv    word-level language tags for those sentences

Run:  python lid_data.py
"""

import glob
import hashlib
import os
import random
import re
import unicodedata

import pandas as pd

from languages import CODE_INFO, display_name, family_of, label_of

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
DATA = os.path.join(BASE, "data")

SEED = 42
ENGLISH_CAP_TATOEBA = 3000     # English side appears in all 112 pairs; cap it
BALANCE_CAP = 3000             # at most this many sentences per language label
MIN_CHARS = 2


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def normalise(text):
    """Key used for duplicate / leakage detection."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"[\W_]+", "", text)


def dominant_script(text):
    counts = {}
    for ch in str(text):
        if not ch.isalpha():
            continue
        try:
            name = unicodedata.name(ch).split()[0]
        except ValueError:
            continue
        if name == "CJK":
            name = "HAN"
        counts[name] = counts.get(name, 0) + 1
    if not counts:
        return "Unknown"
    return max(counts, key=counts.get).title()


def _read_lines(path):
    with open(path, encoding="utf-8") as handle:
        return [ln.strip() for ln in handle.read().split("\n")]


def _stable_bucket(key, buckets=100):
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % buckets


# ----------------------------------------------------------------------------
# loaders
# ----------------------------------------------------------------------------
def load_tatoeba():
    """Return (monolingual rows, parallel rows)."""
    mono, parallel = [], []
    english = []
    pattern = os.path.join(RAW, "tatoeba", "tatoeba.*-eng.*")
    for path in sorted(glob.glob(pattern)):
        base = os.path.basename(path)
        code = base.split(".")[1].split("-")[0]
        side = base.split(".")[-1]
        if side == "eng":
            continue
        foreign = _read_lines(path)
        eng_path = path[: -len(side)] + "eng"
        eng_lines = _read_lines(eng_path) if os.path.exists(eng_path) else []
        for i, text in enumerate(foreign):
            if not text:
                continue
            mono.append({"text": text, "code": code,
                         "source": "Tatoeba", "domain": "daily_life"})
            if i < len(eng_lines) and eng_lines[i]:
                parallel.append({"code": code, "src": text, "eng": eng_lines[i]})
                english.append(eng_lines[i])
    rng = random.Random(SEED)
    english = list(dict.fromkeys(english))
    rng.shuffle(english)
    for text in english[:ENGLISH_CAP_TATOEBA]:
        mono.append({"text": text, "code": "eng",
                     "source": "Tatoeba", "domain": "daily_life"})
    return mono, parallel


def _load_tsv(name, source, domain):
    path = os.path.join(RAW, name)
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if "\t" not in line:
                continue
            code, text = line.rstrip("\n").split("\t", 1)
            if text.strip():
                rows.append({"text": text.strip(), "code": code,
                             "source": source, "domain": domain})
    return rows


def load_seed():
    from seed_data import LANGUAGE_SAMPLES
    from languages import name_to_label

    rows = []
    for name, sentences in LANGUAGE_SAMPLES.items():
        label = name_to_label(name)
        if label is None:
            continue
        for text in sentences:
            rows.append({"text": text, "code": label, "source": "Project seed",
                         "domain": "daily_life"})
    return rows


# ----------------------------------------------------------------------------
# noise (daily-life robustness)
# ----------------------------------------------------------------------------
_EMOJI = ["", " :)", " \U0001F600", " \U0001F44D", " !!", " ..."]
_TAILS = ["", "", " 9876543210", " http://bit.ly/x1", " 5pm", " @raj"]


def add_noise(text, rng):
    """Mimic informal chat: casing, missing punctuation, typos, links, emoji."""
    s = str(text)
    if rng.random() < 0.5:
        s = s.lower()
    if rng.random() < 0.4:
        s = re.sub(r"[.,!?;:\u0964\u3002]", "", s)
    if rng.random() < 0.35 and len(s) > 6:      # typo: drop or double a letter
        i = rng.randrange(1, len(s) - 1)
        s = s[:i] + s[i + 1:] if rng.random() < 0.5 else s[:i] + s[i] + s[i:]
    if rng.random() < 0.3:
        s = s + rng.choice(_TAILS)
    if rng.random() < 0.3:
        s = s + rng.choice(_EMOJI)
    return s.strip() or str(text)


# ----------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------
def assign_splits(df, label_col="label"):
    """Stratified 80/10/10 split, deterministic."""
    rng = random.Random(SEED)
    split = pd.Series("train", index=df.index)
    for _, idx in df.groupby(label_col).groups.items():
        idx = list(idx)
        rng.shuffle(idx)
        n = len(idx)
        n_test = max(1, round(0.10 * n))
        n_val = max(1, round(0.10 * n))
        for i in idx[:n_test]:
            split[i] = "test"
        for i in idx[n_test:n_test + n_val]:
            split[i] = "val"
    return split


def build_language_dataset():
    mono, parallel = load_tatoeba()
    rows = list(mono)
    rows += load_seed()
    rows += _load_tsv("europarl_sample.tsv", "Europarl", "parliament")
    rows += _load_tsv("udhr_sentences.tsv", "UDHR", "legal_formal")
    rows += _load_tsv("genesis_sentences.tsv", "Bible", "religious")
    regional = _load_tsv("regional_sentences.tsv", "IIT-BHU / UD Hindi", "news_literature")
    rows += regional

    df = pd.DataFrame(rows)
    df["label"] = df["code"].map(label_of)
    df["key"] = df["text"].map(normalise)
    df = df[df["key"].str.len() >= MIN_CHARS]

    # drop texts that appear under more than one label (ambiguous, e.g. names)
    n_labels = df.groupby("key")["label"].nunique()
    ambiguous = set(n_labels[n_labels > 1].index)
    df = df[~df["key"].isin(ambiguous)]
    # drop exact / near duplicates (keeps first occurrence) -> no train/test leakage
    df = df.drop_duplicates("key").reset_index(drop=True)
    # class balance: no language may exceed BALANCE_CAP sentences (random sample
    # across its sources), so large corpora such as Europarl cannot dominate
    df = df.sample(frac=1.0, random_state=SEED)
    df = df[df.groupby("label").cumcount() < BALANCE_CAP].reset_index(drop=True)

    df["language"] = df["label"].map(display_name)
    df["family"] = df["label"].map(family_of)
    df["script"] = df["text"].map(dominant_script)
    df["chars"] = df["text"].str.len()
    df["words"] = df["text"].str.split().str.len()
    df["split"] = assign_splits(df)
    cols = ["text", "label", "language", "family", "script", "source",
            "domain", "chars", "words", "split", "code"]
    return df[cols], pd.DataFrame(parallel)


def build_parallel(parallel):
    p = parallel.copy()
    p["label"] = p["code"].map(label_of)
    p["language"] = p["label"].map(display_name)
    p["key"] = p["src"].map(normalise)
    p = p[(p["key"].str.len() >= MIN_CHARS)]
    p = p.drop_duplicates(["label", "key"]).reset_index(drop=True)
    p["split"] = p["key"].map(
        lambda k: "test" if _stable_bucket(k) < 10 else
        ("val" if _stable_bucket(k) < 20 else "train"))
    return p[["label", "language", "src", "eng", "split", "code"]]


# ----------------------------------------------------------------------------
# real code-switched data
# ----------------------------------------------------------------------------
CS_FILES = {
    "SAGT": ("qtd_sagt-ud-{}.conllu", ("tr", "de"), "Turkish-German"),
    "FAME": ("qfn_fame-ud-{}.conllu", ("fy", "nl"), "Frisian-Dutch"),
    "TECT": ("qte_tect-ud-{}.conllu", ("te", "en"), "Telugu-English"),
}
CS_IGNORE = {"other", "univ", "qtd", "_", ""}


def parse_conllu(path):
    sentences, text, toks = [], None, []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith("# text ="):
                text = line[len("# text ="):].strip()
            elif line and not line.startswith("#"):
                cols = line.split("\t")
                if len(cols) >= 10 and "-" not in cols[0] and "." not in cols[0]:
                    m = re.search(r"Lang=([A-Za-z]+)", cols[9])
                    toks.append((cols[1], m.group(1).lower() if m else "other"))
            elif not line.strip():
                if text and toks:
                    sentences.append((text, toks))
                text, toks = None, []
    if text and toks:
        sentences.append((text, toks))
    return sentences


def build_codeswitch():
    sent_rows, tok_rows = [], []
    for source, (pattern, pair, pair_name) in CS_FILES.items():
        for split in ("train", "dev", "test"):
            path = os.path.join(RAW, "codeswitch", pattern.format(split))
            if not os.path.exists(path):
                continue
            for text, toks in parse_conllu(path):
                tags = [t for _, t in toks if t not in CS_IGNORE]
                if not tags:
                    continue
                count = {l: tags.count(l) for l in set(tags)}
                total = sum(count.values())
                dom = max(count, key=count.get)
                minority = 1 - count[dom] / total
                mixed = int(len(count) >= 2 and minority >= 0.10)
                sid = len(sent_rows)
                sent_rows.append({
                    "id": sid, "text": text, "source": source, "pair": pair_name,
                    "lang_a": pair[0], "lang_b": pair[1], "dominant": dom,
                    "languages": "+".join(sorted(count)), "n_tokens": total,
                    "minority_share": round(minority, 3), "is_mixed": mixed,
                    "split": "val" if split == "dev" else split,
                })
                for pos, (tok, tag) in enumerate(toks):
                    tok_rows.append({"sent_id": sid, "pos": pos, "token": tok,
                                     "lang": tag, "source": source,
                                     "split": "val" if split == "dev" else split})
    return pd.DataFrame(sent_rows), pd.DataFrame(tok_rows)


# ----------------------------------------------------------------------------
# real Hinglish (Hinglish-TOP, human written)
# ----------------------------------------------------------------------------
def build_hinglish():
    """Real human-written Hindi-English code-mixed queries and their English originals."""
    rows = []
    folder = os.path.join(RAW, "hinglish_top")
    for split_file, split in (("train.tsv", "train"), ("validation.tsv", "val"), ("test.tsv", "test")):
        path = os.path.join(folder, split_file)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as handle:
            next(handle)
            for line in handle:
                c = line.rstrip("\n").split("\t")
                if len(c) >= 3:
                    rows.append({"text": c[1], "label": "hinglish", "english_original": c[0],
                                 "domain": c[2], "split": split})
                    rows.append({"text": c[0], "label": "english", "english_original": c[0],
                                 "domain": c[2], "split": split})
    return pd.DataFrame(rows)


def main():
    os.makedirs(DATA, exist_ok=True)
    lang_df, parallel = build_language_dataset()
    lang_df.to_csv(os.path.join(DATA, "language_dataset.csv"), index=False, encoding="utf-8")
    par = build_parallel(parallel)
    par.to_csv(os.path.join(DATA, "parallel_corpus.csv"), index=False, encoding="utf-8")
    cs, toks = build_codeswitch()
    cs.to_csv(os.path.join(DATA, "codeswitch_real.csv"), index=False, encoding="utf-8")
    toks.to_csv(os.path.join(DATA, "codeswitch_tokens.csv"), index=False, encoding="utf-8")

    hing = build_hinglish()
    if len(hing):
        hing.to_csv(os.path.join(DATA, "hinglish_real.csv"), index=False, encoding="utf-8")
        print(f"hinglish_real.csv    : {len(hing):,} rows "
              f"({int((hing.label == 'hinglish').sum()):,} real Hinglish queries)")
    print(f"language_dataset.csv : {len(lang_df):,} sentences, "
          f"{lang_df['label'].nunique()} labels, {lang_df['script'].nunique()} scripts")
    print(lang_df.groupby("source").size().to_string())
    print(f"parallel_corpus.csv  : {len(par):,} sentence pairs")
    print(f"codeswitch_real.csv  : {len(cs):,} real code-switched sentences "
          f"({int(cs['is_mixed'].sum()):,} genuinely mixed)")


if __name__ == "__main__":
    main()
