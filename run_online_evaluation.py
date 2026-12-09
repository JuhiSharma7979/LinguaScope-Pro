"""
Finish the evaluations that need an internet connection.

    pip install deep-translator sacrebleu transformers torch
    python run_online_evaluation.py              # 100 held-out pairs for each of 10 languages
    python run_online_evaluation.py --per-language 300

It measures (1) a neural online translator on HELD-OUT sentence pairs (BLEU, chrF and exact match,
into English) and (2) the pretrained multilingual Transformer language detector from
compare_models.py.  Results go to outputs/online_results.json and outputs/tables/online_*.csv.

NOTE: this script could not be run in the environment where the project was built (no internet),
so no online numbers are included in the paper. Run it where the network is available.
"""
import argparse
import json
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
LANGS = ["fra", "deu", "spa", "ita", "por", "rus", "hin", "tur", "nld", "pol"]


def translation(per_language):
    from translator import ENGINE_CODES
    try:
        import sacrebleu
        from deep_translator import GoogleTranslator
    except ImportError:
        return {"status": "not run: pip install deep-translator sacrebleu"}
    par = pd.read_csv(os.path.join(BASE, "data", "parallel_corpus.csv"))
    test = par[par.split == "test"]
    rows, refs, hyps = [], [], []
    for lab in LANGS:
        sub = test[test.label == lab].head(per_language)
        if sub.empty:
            continue
        tr = GoogleTranslator(source=ENGINE_CODES[lab], target="en")
        h = []
        for src in sub.src:
            try:
                h.append(tr.translate(src) or "")
            except Exception as exc:
                return {"status": f"not run: translator unreachable ({type(exc).__name__})"}
        r = sub.eng.tolist()
        bleu = sacrebleu.corpus_bleu(h, [r]).score
        chrf = sacrebleu.corpus_chrf(h, [r]).score
        exact = sum(a.strip().lower() == b.strip().lower() for a, b in zip(h, r)) / len(r)
        rows.append({"Language": lab, "Pairs": len(r), "BLEU": round(bleu, 1), "chrF": round(chrf, 1),
                     "Exact match %": round(exact * 100, 1)})
        refs += r
        hyps += h
    if not rows:
        return {"status": "no data"}
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "tables", "online_translation.csv"), index=False)
    return {"status": "measured", "rows": rows, "overall_bleu": sacrebleu.corpus_bleu(hyps, [refs]).score,
            "overall_chrf": sacrebleu.corpus_chrf(hyps, [refs]).score}


def pretrained():
    import compare_models
    from train import load_splits
    _, _, test = load_splits()
    compare_models.run_pretrained(test)
    path = os.path.join(OUT, "_cmp_pretrained.json")
    return json.load(open(path)) if os.path.exists(path) else {"status": "not run"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-language", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    result = {"translation": translation(a.per_language), "pretrained_transformer": pretrained()}
    with open(os.path.join(OUT, "online_results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=float)
    print(json.dumps(result, indent=2, default=float)[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
