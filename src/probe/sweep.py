"""
Sweep probe performance across every layer and pooling strategy.

For each (pooling, layer) we report:
  - random 5-fold CV AUC   (confounded by algorithm identity)
  - leave-one-algo-out AUC (the honest "does it read difficulty?" number)

We rank by the leave-one-algo-out AUC, because that's the one that can't be
faked by detecting the algorithm family.
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (LeaveOneGroupOut, StratifiedKFold,
                                     cross_val_predict)

from src import config
from src.probe.train import make_probe


def load():
    d = np.load(config.ACTIVATIONS_DIR / "sweep.npz")
    rows = {json.loads(l)["id"]: json.loads(l)
            for l in open(config.LABELS_DIR / "labels.jsonl")}
    y = np.array([rows[i]["label"] for i in d["ids"]])
    groups = np.array([rows[i]["algo"] for i in d["ids"]])
    return d["X_last"], d["X_mean"], y, groups


def pooled_auc(X, y, cv, groups=None):
    proba = cross_val_predict(make_probe(), X, y, cv=cv, groups=groups,
                              method="predict_proba")[:, 1]
    return roc_auc_score(y, proba)


def main():
    X_last, X_mean, y, groups = load()
    L = X_last.shape[1]
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    logo = LeaveOneGroupOut()

    print(f"{y.sum()} in-band / {len(y)} ({y.mean():.0%} pos). "
          f"{L} layers. Ranking by leave-one-algo-out AUC.\n")
    results = []
    for name, Xall in [("last", X_last), ("mean", X_mean)]:
        for layer in range(L):
            X = Xall[:, layer, :]
            auc_r = pooled_auc(X, y, skf)
            auc_g = pooled_auc(X, y, logo, groups=groups)
            results.append((name, layer, auc_r, auc_g))

    results.sort(key=lambda r: r[3], reverse=True)
    print(f"{'pool':>5} {'layer':>5} {'randomAUC':>10} {'LOAO-AUC':>10}")
    print("-" * 34)
    for name, layer, auc_r, auc_g in results[:12]:
        print(f"{name:>5} {layer:>5} {auc_r:>10.3f} {auc_g:>10.3f}")
    print("...")
    best = results[0]
    print(f"\nBest by honest (LOAO) AUC: pool={best[0]} layer={best[1]} "
          f"-> random={best[2]:.3f}, LOAO={best[3]:.3f}")


if __name__ == "__main__":
    main()
