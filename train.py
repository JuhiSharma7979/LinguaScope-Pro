"""
Train the LinguaScope language-identification model.

    python train.py

Reads  data/language_dataset.csv   (built by python lid_data.py)
Writes outputs/model.joblib        (the deployed model)
"""

import os
import random
import sys
import time

import pandas as pd

from lid_data import add_noise
from lid_model import LIDModel

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
NOISE_FRACTION = 0.20       # share of training sentences duplicated with chat-style noise


def load_splits(path=None):
    path = path or os.path.join(BASE, "data", "language_dataset.csv")
    if not os.path.exists(path):
        print("Dataset missing -> building it first (python lid_data.py)")
        import lid_data
        lid_data.main()
    df = pd.read_csv(path)
    return df[df.split == "train"], df[df.split == "val"], df[df.split == "test"]


def augment(train, seed=1):
    rng = random.Random(seed)
    extra = train.sample(frac=NOISE_FRACTION, random_state=seed).copy()
    extra["text"] = [add_noise(t, rng) for t in extra["text"]]
    return pd.concat([train, extra], ignore_index=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    train, val, test = load_splits()
    train_aug = augment(train)
    print(f"Training sentences : {len(train):,} (+{len(train_aug) - len(train):,} noisy copies)")
    print(f"Validation / test  : {len(val):,} / {len(test):,}")
    print(f"Languages (labels) : {train['label'].nunique()}")

    start = time.time()
    model = LIDModel().fit(train_aug["text"], train_aug["label"],
                           val["text"], val["label"],
                           checkpoint_dir=os.path.join(OUT, "_ckpt"))
    seconds = time.time() - start

    path = os.path.join(OUT, "model.joblib")
    model.save(path)
    size_mb = os.path.getsize(path) / 1e6

    import json
    with open(os.path.join(OUT, "train_info.json"), "w") as f:
        json.dump({"svm_train_seconds": seconds, "model_size_mb": size_mb}, f)
    pred = model.predict(test["text"])
    acc = float((pred == test["label"].values).mean())
    print(f"\nTraining time      : {seconds / 60:.1f} min")
    print(f"Model size         : {size_mb:.1f} MB  ->  {path}")
    print(f"Test accuracy      : {acc:.2%}")
    import shutil
    shutil.rmtree(os.path.join(OUT, "_ckpt"), ignore_errors=True)
    print("Run  python evaluate.py  for the full tables, figures and report.")


if __name__ == "__main__":
    sys.exit(main())
