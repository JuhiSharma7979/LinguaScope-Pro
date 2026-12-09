"""
Download every raw corpus used by LinguaScope Pro (needs internet once).

Sources (all public, fetched from GitHub):
  1. LASER / Tatoeba   112 languages, daily-life sentences + English translations
  2. NLTK Europarl     11 languages, formal parliamentary speech
  3. NLTK UDHR         Universal Declaration of Human Rights, many languages
  4. NLTK Genesis      Bible text, several languages
  5. UD SAGT           REAL code-switched Turkish-German speech transcripts
  6. UD Fame           REAL code-switched Frisian-Dutch speech transcripts
  7. UD TECT           REAL code-switched Telugu-English (romanised) messages
  8. GLUECoS           Romanised Hinglish word list (vocabulary only)
  9. IIT (BHU) Varanasi  Bhojpuri, Magahi, Maithili raw text (CC BY-NC-SA 4.0)
 10. UD Hindi-HDTB     Hindi news sentences (CC BY-NC-SA 4.0)
 11. Hinglish-TOP      10,000 REAL human-written Hindi-English code-mixed queries
                       with their English originals (Apache-2.0, Google Research)

Usage:
    python download_sources.py            # downloads into data/raw
    python download_sources.py --dest X   # downloads into folder X
"""

import argparse
import io
import os
import random
import re
import shutil
import tarfile
import urllib.request
import zipfile

BASE = os.path.dirname(os.path.abspath(__file__))

NLTK = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/{}.zip"
GH_TAR = "https://codeload.github.com/{}/tar.gz/refs/heads/{}"

EUROPARL = {
    "danish": "dan", "dutch": "nld", "english": "eng", "finnish": "fin",
    "french": "fra", "german": "deu", "greek": "ell", "italian": "ita",
    "portuguese": "por", "spanish": "spa", "swedish": "swe",
}

UDHR = {  # UDHR file name -> ISO 639-3
    "Afrikaans-Latin1": "afr", "Albanian_Shqip-Latin1": "sqi",
    "Asturian_Bable-Latin1": "ast", "Basque_Euskara-Latin1": "eus",
    "Bengali-UTF8": "ben", "Bosnian_Bosanski-UTF8": "bos",
    "Breton-Latin1": "bre", "Bulgarian_Balgarski-UTF8": "bul",
    "Catalan_Catala-Latin1": "cat", "Cebuano-Latin1": "ceb",
    "Chinese_Mandarin-UTF8": "cmn", "Czech_Cesky-UTF8": "ces",
    "Danish_Dansk-Latin1": "dan", "Dutch_Nederlands-Latin1": "nld",
    "English-Latin1": "eng", "Esperanto-UTF8": "epo",
    "Estonian_Eesti-Latin1": "est", "Finnish_Suomi-Latin1": "fin",
    "French_Francais-Latin1": "fra", "Frisian-Latin1": "fry",
    "Galician_Galego-Latin1": "glg", "German_Deutsch-Latin1": "deu",
    "Greek_Ellinika-UTF8": "ell", "Hebrew_Ivrit-UTF8": "heb",
    "Hindi-UTF8": "hin", "Hungarian_Magyar-UTF8": "hun",
    "Icelandic_Yslenska-Latin1": "isl", "Indonesian-Latin1": "ind",
    "IrishGaelic_Gaeilge-Latin1": "gle", "Italian_Italiano-Latin1": "ita",
    "Japanese_Nihongo-UTF8": "jpn", "Javanese-Latin1": "jav",
    "Kazakh-UTF8": "kaz", "Korean_Hankuko-UTF8": "kor",
    "Kurdish-UTF8": "kur", "Latin_Latina-Latin1": "lat",
    "Latvian-Latin1": "lvs", "Macedonian-UTF8": "mkd",
    "Malay_BahasaMelayu-Latin1": "zsm", "Marathi-UTF8": "mar",
    "Mongolian_Khalkha-UTF8": "mon",
    "Norwegian_Norsk-Bokmal-Latin1": "nob",
    "Norwegian_Norsk-Nynorsk-Latin1": "nno",
    "OccitanAuvergnat-Latin1": "oci",
    "Portuguese_Portugues-Latin1": "por", "Russian_Russky-UTF8": "rus",
    "ScottishGaelic_GaidhligAlbanach-Latin1": "gla",
    "Serbian_Srpski-UTF8": "srp", "Spanish_Espanol-Latin1": "spa",
    "Swahili_Kiswahili-Latin1": "swh", "Swedish_Svenska-Latin1": "swe",
    "Tamil-UTF8": "tam", "Turkish_Turkce-UTF8": "tur",
    "Ukrainian-UTF8": "ukr", "Uzbek-Latin1": "uzb",
    "Vietnamese-UTF8": "vie", "Welsh_Cymraeg-Latin1": "cym",
    "Xhosa-Latin1": "xho",
}

GENESIS = {"finnish.txt": "fin", "french.txt": "fra", "german.txt": "deu",
           "portuguese.txt": "por", "swedish.txt": "swe",
           "english-web.txt": "eng"}


def fetch(url, what):
    print(f"  downloading {what} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "linguascope"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def get_tatoeba(dest):
    out = os.path.join(dest, "tatoeba")
    os.makedirs(out, exist_ok=True)
    blob = fetch(GH_TAR.format("facebookresearch/LASER", "main"), "LASER/Tatoeba")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for m in tar.getmembers():
            if "/data/tatoeba/v1/" in m.name and m.isfile():
                name = os.path.basename(m.name)
                with open(os.path.join(out, name), "wb") as f:
                    f.write(tar.extractfile(m).read())


def get_codeswitch(dest):
    out = os.path.join(dest, "codeswitch")
    os.makedirs(out, exist_ok=True)
    repos = {
        "UniversalDependencies/UD_Turkish_German-SAGT": ("master", "qtd_sagt-ud-", "SAGT"),
        "UniversalDependencies/UD_Frisian_Dutch-Fame": ("master", "qfn_fame-ud-", "FAME"),
        "UniversalDependencies/UD_Telugu_English-TECT": ("master", "qte_tect-ud-", "TECT"),
    }
    for repo, (branch, prefix, tag) in repos.items():
        blob = fetch(GH_TAR.format(repo, branch), repo.split("/")[1])
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            for m in tar.getmembers():
                base = os.path.basename(m.name)
                if m.isfile() and base.startswith(prefix) and base.endswith(".conllu"):
                    with open(os.path.join(out, base), "wb") as f:
                        f.write(tar.extractfile(m).read())
                if m.isfile() and base == "LICENSE.txt":
                    with open(os.path.join(out, f"LICENSE_{tag}.txt"), "wb") as f:
                        f.write(tar.extractfile(m).read())
    blob = fetch(GH_TAR.format("microsoft/GLUECoS", "master"), "GLUECoS word list")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for m in tar.getmembers():
            if m.isfile() and m.name.endswith("/all_roman.txt"):
                with open(os.path.join(out, "hinglish_roman_vocab.txt"), "wb") as f:
                    f.write(tar.extractfile(m).read())


def _sentences(text):
    parts = re.split(r"(?<=[.!?\u0964\u3002])\s+|\n+", text)
    return [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]


def get_nltk_subsets(dest, per_language=2500, seed=42):
    rng = random.Random(seed)

    # --- Europarl -------------------------------------------------------
    z = zipfile.ZipFile(io.BytesIO(fetch(NLTK.format("europarl_raw"), "Europarl")))
    rows = []
    for folder, code in EUROPARL.items():
        lines = []
        for name in z.namelist():
            if name.startswith(f"europarl_raw/{folder}/") and not name.endswith("/"):
                for ln in z.read(name).decode("utf-8", "ignore").splitlines():
                    ln = ln.strip()
                    if 25 <= len(ln) <= 300 and not ln.startswith("<"):
                        lines.append(ln)
        rng.shuffle(lines)
        rows += [(code, ln) for ln in lines[:per_language]]
    with open(os.path.join(dest, "europarl_sample.tsv"), "w", encoding="utf-8") as f:
        for code, ln in rows:
            f.write(f"{code}\t{ln}\n")

    # --- UDHR -----------------------------------------------------------
    z = zipfile.ZipFile(io.BytesIO(fetch(NLTK.format("udhr"), "UDHR")))
    rows = []
    for fname, code in UDHR.items():
        path = f"udhr/{fname}"
        if path not in z.namelist():
            continue
        enc = "utf-8" if fname.endswith("UTF8") else "latin-1"
        text = z.read(path).decode(enc, "ignore")
        for s in _sentences(text):
            if len(s) >= 20:
                rows.append((code, s))
    with open(os.path.join(dest, "udhr_sentences.tsv"), "w", encoding="utf-8") as f:
        for code, s in rows:
            f.write(f"{code}\t{s}\n")

    # --- Genesis (Bible) --------------------------------------------------
    z = zipfile.ZipFile(io.BytesIO(fetch(NLTK.format("genesis"), "Genesis")))
    rows = []
    for fname, code in GENESIS.items():
        text = z.read(f"genesis/{fname}").decode("utf-8", "ignore")
        sents = [s for s in _sentences(text) if 20 <= len(s) <= 300]
        rng.shuffle(sents)
        rows += [(code, s) for s in sents[:600]]
    with open(os.path.join(dest, "genesis_sentences.tsv"), "w", encoding="utf-8") as f:
        for code, s in rows:
            f.write(f"{code}\t{s}\n")


REGIONAL = {"bhojpuri": "bho", "magahi": "mag", "maithili": "mai"}
REGIONAL_CAP = 6000          # sentences kept per regional language / Hindi


def _devanagari_share(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "\u0900" <= c <= "\u097F") / len(letters)


def get_regional(dest, seed=42):
    """Bhojpuri, Magahi, Maithili (IIT BHU) + Hindi news (UD HDTB)."""
    rng = random.Random(seed)
    rows = []
    repo = "singhakr/Bhojpuri-Magahi-and-Maithili-Linguistic-Resources"
    blob = fetch(GH_TAR.format(repo, "main"), "Bhojpuri/Magahi/Maithili corpora")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for m in tar.getmembers():
            base = m.name.split("/", 1)[-1]
            for lang, code in REGIONAL.items():
                if base == f"{lang}/raw-text/{lang}-all.txt":
                    text = tar.extractfile(m).read().decode("utf-8", "ignore")
                    lines = []
                    for ln in text.split("\n"):
                        ln = re.sub(r"\s+", " ", ln).strip()
                        if 20 <= len(ln) <= 300 and _devanagari_share(ln) >= 0.8:
                            lines.append(ln)
                    lines = list(dict.fromkeys(lines))
                    rng.shuffle(lines)
                    rows += [(code, ln) for ln in lines[:REGIONAL_CAP]]
            if base == "LICENSE.md":
                with open(os.path.join(dest, "codeswitch", "LICENSE_IITBHU_regional.md"), "wb") as f:
                    f.write(tar.extractfile(m).read())
    blob = fetch(GH_TAR.format("UniversalDependencies/UD_Hindi-HDTB", "master"), "UD Hindi-HDTB")
    hindi = []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for m in tar.getmembers():
            if m.isfile() and m.name.endswith("-train.conllu"):
                for ln in tar.extractfile(m).read().decode("utf-8", "ignore").split("\n"):
                    if ln.startswith("# text ="):
                        t = ln[8:].strip()
                        if 20 <= len(t) <= 300:
                            hindi.append(t)
    hindi = list(dict.fromkeys(hindi))
    rng.shuffle(hindi)
    rows += [("hin", t) for t in hindi[:REGIONAL_CAP]]
    with open(os.path.join(dest, "regional_sentences.tsv"), "w", encoding="utf-8") as f:
        for code, t in rows:
            f.write(f"{code}\t{t}\n")


def get_hinglish_top(dest):
    """Human-annotated Hinglish-TOP: real Hindi-English code-mixed queries."""
    blob = fetch(GH_TAR.format("google-research-datasets/Hinglish-TOP-Dataset", "main"),
                 "Hinglish-TOP")
    out = os.path.join(dest, "hinglish_top")
    os.makedirs(out, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            if "/Human Annotated Data/" in m.name and m.name.endswith(".tsv"):
                name = os.path.basename(m.name)
                lines = tar.extractfile(m).read().decode("utf-8", "ignore").split("\n")
                with open(os.path.join(out, name), "w", encoding="utf-8") as f:
                    f.write("en_query\tcs_query\tdomain\n")
                    for ln in lines[1:]:
                        c = ln.split("\t")
                        if len(c) >= 5 and c[0].strip() and c[1].strip():
                            f.write(f"{c[0].strip()}\t{c[1].strip()}\t{c[4].strip()}\n")
            if m.name.endswith("LICENSE.md"):
                with open(os.path.join(out, "LICENSE_Hinglish-TOP.md"), "wb") as f:
                    f.write(tar.extractfile(m).read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default=os.path.join(BASE, "data", "raw"))
    parser.add_argument("--only", default="all",
                        help="comma list of: base, regional, hinglish (default all)")
    args = parser.parse_args()
    os.makedirs(args.dest, exist_ok=True)
    only = set(args.only.split(","))
    print("Downloading corpora into", args.dest)
    if only & {"all", "base"}:
        get_tatoeba(args.dest)
        get_codeswitch(args.dest)
        get_nltk_subsets(args.dest)
    if only & {"all", "regional"}:
        os.makedirs(os.path.join(args.dest, "codeswitch"), exist_ok=True)
        get_regional(args.dest)
    if only & {"all", "hinglish"}:
        get_hinglish_top(args.dest)
    print("Done.")


if __name__ == "__main__":
    main()
