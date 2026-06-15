"""
Component: the PROBE (the heart of PROPEL).

Train a linear probe to predict the in-band label from a frozen activation.
We evaluate three ways:
  1. random 5-fold CV AUC      -> can it predict difficulty on held-out tasks?
  2. leave-one-algorithm-out   -> does it read DIFFICULTY, not algorithm identity?
  3. shuffled-label control     -> sanity: must be ~0.5 (no leakage)

A linear probe (not an MLP) because with ~181 examples / 1536 features an MLP
would overfit; linear asks the honest question "is difficulty linearly
decodable from the activation?"
"""
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (LeaveOneGroupOut, StratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config


def load_data():
    # use the swept activations, sliced to the chosen pooling + layer
    d = np.load(config.ACTIVATIONS_DIR / "sweep.npz")
    ids = d["ids"]
    Xall = d["X_mean"] if config.POOLING == "mean" else d["X_last"]
    X = Xall[:, config.LAYER, :]
    rows = {}
    for line in open(config.LABELS_DIR / "labels.jsonl"):
        r = json.loads(line)
        rows[r["id"]] = r
    y = np.array([rows[i]["label"] for i in ids])
    groups = np.array([rows[i]["algo"] for i in ids])
    return X, y, groups


def make_probe():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0),
    )


def pooled_auc(X, y, cv, groups=None):
    """Out-of-fold predictions pooled into a single AUC."""
    proba = cross_val_predict(make_probe(), X, y, cv=cv, groups=groups,
                              method="predict_proba")[:, 1]
    return roc_auc_score(y, proba)


def main():
    X, y, groups = load_data()
    n, d = X.shape
    print(f"Data: {n} tasks, {d}-dim activations, "
          f"{y.sum()} in-band / {n - y.sum()} out ({y.mean():.0%} positive)")
    print(f"Baselines: chance AUC = 0.500 | always-'out' accuracy = "
          f"{1 - y.mean():.0%} (why we use AUC, not accuracy)\n")

    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    auc_random = pooled_auc(X, y, skf)

    logo = LeaveOneGroupOut()
    auc_grouped = pooled_auc(X, y, logo, groups=groups)

    rng = np.random.default_rng(0)
    auc_ctrl = pooled_auc(X, rng.permutation(y), skf)

    print("=" * 60)
    print(f"  1. Random 5-fold CV AUC        : {auc_random:.3f}")
    print(f"  2. Leave-one-algo-out AUC      : {auc_grouped:.3f}")
    print(f"  3. Shuffled-label control AUC  : {auc_ctrl:.3f}  (want ~0.5)")
    print("=" * 60)

    # fit a final probe on all data and save it (for Phase 2 reuse)
    probe = make_probe().fit(X, y)
    out = config.PROBES_DIR / "probe.joblib"
    joblib.dump(probe, out)
    print(f"\nSaved probe trained on all data -> {out}")


if __name__ == "__main__":
    main()
