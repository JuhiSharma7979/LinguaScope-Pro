"""
Compare model families on the SAME data, SAME split and SAME test sentences:

    1. Linear SVM  (LinguaScope Pro, hashed char+word n-grams)
    2. FastText    (supervised, character n-grams)           pip install fasttext-wheel
    3. FastText quantised (smaller model)
    4. Transformer (small char-level encoder trained FROM SCRATCH)   pip install tensorflow-cpu
    5. Pretrained multilingual Transformer (XLM-RoBERTa language detector)
       - runs only if huggingface.co is reachable and `transformers` is installed

For every model: accuracy, macro-F1, inference speed (sentences/second and
milliseconds for one sentence), model size on disk and training time.

    python compare_models.py                      # all models
    python compare_models.py --models fasttext    # one model
    python compare_models.py --epochs 4           # transformer epochs

Results are cached in outputs/_cmp_<model>.json so an interrupted run resumes.
The final table is written by  python compare_models.py --report
"""
import argparse
import json
import os
import random
import time
import urllib.request

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from lid_model import preprocess
from train import augment, load_splits

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
SPEED_N = 2000
LATENCY_N = 200


def cache_path(name):
    return os.path.join(OUT, f"_cmp_{name}.json")


def save(name, rec):
    with open(cache_path(name), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"  {name}: acc {rec.get('accuracy', float('nan')):.4f}  "
          f"macroF1 {rec.get('macro_f1', float('nan')):.4f}", flush=True)


def scores(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_precision": float(p),
            "macro_recall": float(r), "macro_f1": float(f)}


def timing(predict_batch, predict_one, texts):
    """throughput on SPEED_N sentences and mean single-sentence latency."""
    sample = texts[:SPEED_N]
    predict_batch(sample[:50])                       # warm-up
    t0 = time.time()
    predict_batch(sample)
    throughput = len(sample) / (time.time() - t0)
    t0 = time.time()
    for t in texts[:LATENCY_N]:
        predict_one(t)
    latency_ms = (time.time() - t0) / LATENCY_N * 1000
    return {"sentences_per_sec": float(throughput), "latency_ms": float(latency_ms)}


def dir_size_mb(path):
    return os.path.getsize(path) / 1e6


# ----------------------------------------------------------------------------
def run_svm(test, info):
    from linguascope import load_model
    m = load_model()
    texts, y = test["text"].tolist(), test["label"].values
    rec = scores(y, m.predict(texts))
    rec.update(timing(m.predict, lambda t: m.predict([t]), texts))
    rec["size_mb"] = dir_size_mb(os.path.join(OUT, "model.joblib"))
    rec["parameters"] = int(m.coef_.nnz)
    rec["train_seconds"] = info.get("svm_train_seconds")
    rec["name"] = "Linear SVM (LinguaScope Pro)"
    save("svm", rec)


def _ft_file(df, path):
    with open(path, "w", encoding="utf-8") as f:
        for t, l in zip(df["text"], df["label"]):
            t = preprocess(t).replace("\n", " ")
            f.write(f"__label__{l} {t}\n")


def run_fasttext(train_aug, test, quantised=False):
    import fasttext
    tmp = os.path.join(OUT, "_ft_train.txt")
    _ft_file(train_aug, tmp)
    t0 = time.time()
    model = fasttext.train_supervised(input=tmp, dim=64, minn=1, maxn=5, wordNgrams=1,
                                      epoch=15, lr=0.6, loss="softmax", thread=1,
                                      bucket=1000000, verbose=0)
    secs = time.time() - t0
    path = os.path.join(OUT, "_ft.bin")
    model.save_model(path)
    name = "fasttext"
    if quantised:
        model.quantize(input=tmp, retrain=False, qnorm=True, cutoff=200000)
        path = os.path.join(OUT, "_ft_q.ftz")
        model.save_model(path)
        name = "fasttext_q"

    def predict(texts):
        labs, _ = model.predict([preprocess(t).replace("\n", " ") for t in texts], k=1)
        return np.array([l[0].replace("__label__", "") for l in labs])

    texts, y = test["text"].tolist(), test["label"].values
    rec = scores(y, predict(texts))
    rec.update(timing(predict, lambda t: predict([t]), texts))
    rec["size_mb"] = dir_size_mb(path)
    rec["parameters"] = int(model.get_input_matrix().size + model.get_output_matrix().size) \
        if not quantised else None
    rec["train_seconds"] = secs
    rec["name"] = "FastText (quantised)" if quantised else "FastText"
    save(name, rec)
    os.remove(tmp)
    for p in (os.path.join(OUT, "_ft.bin"),):
        if os.path.exists(p):
            os.remove(p)
    if quantised and os.path.exists(path):
        os.remove(path)


# ----------------------------------------------------------------------------
def run_transformer(train_aug, val, test, epochs=4, d_model=96, max_len=80, batch=128,
                    lr=1e-3, warmup=500, tag='transformer'):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    from collections import Counter
    tf.random.set_seed(1)
    random.seed(1)
    np.random.seed(1)

    classes = sorted(train_aug["label"].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    chars = Counter(ch for t in train_aug["text"] for ch in preprocess(t))
    vocab = {ch: i + 2 for i, (ch, c) in enumerate(chars.most_common(8000)) if c >= 3}

    def encode(texts):
        seqs = [[vocab.get(ch, 1) for ch in preprocess(t)[:max_len]] or [1] for t in texts]
        return seqs

    def pad(seqs):
        L = max(len(s) for s in seqs)
        arr = np.zeros((len(seqs), L), dtype=np.int32)
        for i, s in enumerate(seqs):
            arr[i, :len(s)] = s
        return arr

    Xtr = encode(train_aug["text"])
    ytr = np.array([cidx[l] for l in train_aug["label"]], dtype=np.int32)

    class Block(tf.keras.layers.Layer):
        def __init__(self, d, heads, ff):
            super().__init__()
            self.att = tf.keras.layers.MultiHeadAttention(heads, d // heads)
            self.n1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
            self.n2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
            self.f1 = tf.keras.layers.Dense(ff, activation="gelu")
            self.f2 = tf.keras.layers.Dense(d)
            self.drop = tf.keras.layers.Dropout(0.1)

        def call(self, x, pad_mask, training=False):
            amask = pad_mask[:, None, None, :]
            a = self.att(x, x, attention_mask=amask, training=training)
            x = self.n1(x + self.drop(a, training=training))
            return self.n2(x + self.drop(self.f2(self.f1(x)), training=training))

    class Net(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.emb = tf.keras.layers.Embedding(len(vocab) + 2, d_model)
            self.pos = tf.keras.layers.Embedding(max_len + 1, d_model)
            self.b1, self.b2 = Block(d_model, 4, 2 * d_model), Block(d_model, 4, 2 * d_model)
            self.out = tf.keras.layers.Dense(len(classes))

        def call(self, ids, training=False):
            mask = tf.not_equal(ids, 0)
            pos = tf.range(tf.shape(ids)[1])[None, :]
            x = self.emb(ids) + self.pos(pos)
            x = self.b2(self.b1(x, pad_mask=mask, training=training), pad_mask=mask, training=training)
            m = tf.cast(mask, x.dtype)[:, :, None]
            pooled = tf.reduce_sum(x * m, 1) / tf.maximum(tf.reduce_sum(m, 1), 1.0)
            return self.out(pooled)

    net = Net()
    steps_per_epoch = int(np.ceil(len(Xtr) / batch))
    total_steps = steps_per_epoch * epochs

    class WarmupCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
        def __call__(self, step):
            step = tf.cast(step, tf.float32)
            warm = tf.minimum(1.0, (step + 1.0) / float(warmup))
            cos = 0.05 + 0.95 * 0.5 * (1.0 + tf.cos(3.14159265 * tf.minimum(1.0, step / float(total_steps))))
            return lr * warm * cos

        def get_config(self):
            return {}

    sched = WarmupCosine()
    opt = tf.keras.optimizers.Adam(sched)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function(reduce_retracing=True)
    def step(ids, y):
        with tf.GradientTape() as tape:
            loss = loss_fn(y, net(ids, training=True))
        opt.apply_gradients(zip(tape.gradient(loss, net.trainable_variables), net.trainable_variables))
        return loss

    def predict_ids(seqs, bs=256):
        out = []
        order = np.argsort([len(s) for s in seqs])
        for i in range(0, len(seqs), bs):
            idx = order[i:i + bs]
            logits = net(pad([seqs[j] for j in idx]), training=False).numpy()
            out.append((idx, logits.argmax(1)))
        pred = np.zeros(len(seqs), dtype=np.int32)
        for idx, p in out:
            pred[idx] = p
        return pred

    t0 = time.time()
    rng = np.random.RandomState(1)
    ckpt = os.path.join(OUT, f"_{tag}_ckpt.weights.h5")
    meta_path = os.path.join(OUT, f"_{tag}_ckpt.json")
    start_ep, spent = 0, 0.0
    if os.path.exists(ckpt) and os.path.exists(meta_path):      # resume after interruption
        meta = json.load(open(meta_path))
        net(tf.constant(pad(Xtr[:2])), training=False)
        net.load_weights(ckpt)
        start_ep, spent = meta["epoch"], meta["seconds"]
        opt.iterations.assign(start_ep * steps_per_epoch)
        for _ in range(start_ep):
            rng.permutation(len(Xtr))
            rng.shuffle(np.arange(1))
        print(f"  resumed from epoch {start_ep}", flush=True)
    t0 = time.time() - spent
    for ep in range(start_ep, epochs):
        rng = np.random.RandomState(100 + ep)
        perm = rng.permutation(len(Xtr))
        chunk = batch * 40                               # bucket by length inside chunks
        batches = []
        for c in range(0, len(perm), chunk):
            part = sorted(perm[c:c + chunk], key=lambda i: len(Xtr[i]))
            batches += [part[i:i + batch] for i in range(0, len(part), batch)]
        rng.shuffle(batches)
        total = 0.0
        for bi, b in enumerate(batches):
            total += float(step(tf.constant(pad([Xtr[i] for i in b])), tf.constant(ytr[b])))
            if bi % 200 == 0:
                print(f"    epoch {ep + 1} batch {bi}/{len(batches)}  {(time.time() - t0) / 60:.1f} min", flush=True)
        vs = encode(val["text"])
        vacc = float((predict_ids(vs) == np.array([cidx[l] for l in val["label"]])).mean())
        print(f"  epoch {ep + 1}/{epochs}  loss {total / len(batches):.3f}  val acc {vacc:.4f}  "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        net.save_weights(ckpt)
        json.dump({"epoch": ep + 1, "seconds": time.time() - t0}, open(meta_path, "w"))
    secs = time.time() - t0

    texts, y = test["text"].tolist(), test["label"].values
    seqs = encode(texts)
    pred = np.array(classes)[predict_ids(seqs)]
    rec = scores(y, pred)

    def batch_fn(ts):
        return predict_ids(encode(ts))

    rec.update(timing(batch_fn, lambda t: batch_fn([t]), texts))
    params = int(sum(np.prod(v.shape) for v in net.trainable_variables))
    wpath = os.path.join(OUT, "_tf.weights.h5")
    net.save_weights(wpath)
    rec["size_mb"] = dir_size_mb(wpath)
    os.remove(wpath)
    rec["parameters"] = params
    rec["train_seconds"] = secs
    rec["epochs"] = epochs
    rec["name"] = "Transformer encoder (from scratch, char-level)"
    rec["lr"], rec["warmup_steps"] = lr, warmup
    save(tag, rec)
    for p in (ckpt, meta_path):
        if os.path.exists(p):
            os.remove(p)


# ----------------------------------------------------------------------------
PRETRAINED = "papluca/xlm-roberta-base-language-detection"
PRETRAINED_LANGS = {"ar": "ara", "bg": "bul", "de": "deu", "el": "ell", "en": "eng", "es": "spa",
                    "fr": "fra", "hi": "hin", "it": "ita", "ja": "jpn", "nl": "nld", "pl": "pol",
                    "pt": "por", "ru": "rus", "sw": "swh", "th": "tha", "tr": "tur", "ur": "urd",
                    "vi": "vie", "zh": "zho"}


def run_pretrained(test, n=1500):
    rec = {"name": "Pretrained XLM-RoBERTa language detector", "status": "not run"}
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=8)
        reachable = True
    except Exception:
        reachable = False
    if not reachable:
        rec["status"] = "not measured: huggingface.co is not reachable from this machine"
        save("pretrained", rec)
        return
    try:
        from transformers import pipeline
        clf = pipeline("text-classification", model=PRETRAINED, top_k=1)
    except Exception as e:  # transformers / torch missing
        rec["status"] = f"not measured: {type(e).__name__}: {str(e)[:80]}"
        save("pretrained", rec)
        return
    sub = test[test["label"].isin(PRETRAINED_LANGS.values())].head(n)
    texts, y = sub["text"].tolist(), sub["label"].values

    def predict(ts):
        return np.array([PRETRAINED_LANGS.get(o[0]["label"], o[0]["label"])
                         for o in clf(ts, truncation=True)])

    t0 = time.time()
    pred = predict(texts)
    rec.update(scores(y, pred))
    rec["sentences_per_sec"] = len(texts) / (time.time() - t0)
    rec["latency_ms"] = rec.get("latency_ms", None)
    rec["status"] = f"measured on the {len(PRETRAINED_LANGS)} languages it supports ({len(sub)} sentences)"
    save("pretrained", rec)


# ----------------------------------------------------------------------------
def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from evaluate import FIG, NAVY, ORANGE, TEAL, save_fig, table_png
    rows, full = [], {}
    for key in ("svm", "fasttext", "fasttext_q", "transformer", "pretrained"):
        p = cache_path(key)
        if not os.path.exists(p):
            continue
        r = json.load(open(p, encoding="utf-8"))
        full[key] = r
        if "accuracy" not in r:
            rows.append({"Model": r["name"], "Accuracy": None, "Macro-F1": None,
                         "Speed (sent/s)": None, "One sentence (ms)": None,
                         "Model size (MB)": None, "Training time": r["status"]})
            continue
        ts = r.get("train_seconds")
        rows.append({"Model": r["name"], "Accuracy": r["accuracy"], "Macro-F1": r["macro_f1"],
                     "Speed (sent/s)": f"{r['sentences_per_sec']:,.0f}",
                     "One sentence (ms)": f"{r['latency_ms']:.2f}" if r.get("latency_ms") else "-",
                     "Model size (MB)": f"{r['size_mb']:.1f}",
                     "Training time": "-" if ts is None else f"{ts / 60:.1f} min"})
    df = pd.DataFrame(rows)
    full["table"] = rows
    with open(os.path.join(OUT, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2, default=float)
    table_png(df, "Model families on the same data and test set", "model_families",
              pct_cols=("Accuracy", "Macro-F1"), col_widths=[40, 11, 11, 15, 17, 16, 22], font=11,
              note="Same training sentences, same held-out test sentences for every row.")
    ok = [r for r in full.values() if isinstance(r, dict) and "accuracy" in r]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for r, col in zip(ok, (TEAL, ORANGE, "#8E7DBE", NAVY)):
        ax.scatter(r["sentences_per_sec"], r["accuracy"] * 100, s=60 + 28 * (r["size_mb"] ** 0.5),
                   color=col, alpha=0.85, edgecolor="white")
        ax.annotate(r["name"].split("(")[0].strip(), (r["sentences_per_sec"], r["accuracy"] * 100),
                    textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Inference speed (sentences / second, log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs speed (bubble size = model size)", fontweight="bold", color=NAVY)
    ax.grid(alpha=0.3)
    save_fig(fig, "model_families")
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="svm,fasttext,fasttext_q,transformer,pretrained")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tune", action="store_true", help="quick learning-rate test on a subset")
    a = ap.parse_args()
    if a.report:
        return report()
    train, val, test = load_splits()
    train_aug = augment(train)
    info_path = os.path.join(OUT, "train_info.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    todo = a.models.split(",")
    if "svm" in todo:
        run_svm(test, info)
    if "fasttext" in todo:
        run_fasttext(train_aug, test)
    if "fasttext_q" in todo:
        run_fasttext(train_aug, test, quantised=True)
    if a.tune:                                    # learning-rate search on validation data
        sub = train_aug.sample(n=30000, random_state=3)
        vsub = val.sample(n=3000, random_state=3)
        for lr in (3e-4, 1e-3):
            print(f"-- tuning lr={lr}", flush=True)
            run_transformer(sub, vsub, test.head(500), epochs=3, lr=lr, warmup=300, tag=f"tune_{lr}")
        return
    if "transformer" in todo:
        run_transformer(train_aug, val, test, epochs=a.epochs, lr=a.lr)
    if "pretrained" in todo:
        run_pretrained(test)
    report()


if __name__ == "__main__":
    main()
