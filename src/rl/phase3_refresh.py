"""
Phase 3 mitigation #1: refresh the probe on the generator's shifted distribution.

We have two true-labeled sets, each with activations:
  - ORIGINAL  : base-generator corpus (Phase 1)         sweep.npz + labels.jsonl
  - SHIFTED   : trained-generator corpus (Phase 2/3)    shifted_sweep.npz + shifted_labels.jsonl

Compare, on the SHIFTED distribution:
  (a) OLD probe (trained on ORIGINAL only)  -> shows the calibration blind spot
  (b) REFRESHED probe (ORIGINAL + half SHIFTED), tested on held-out SHIFTED half
If (b) > (a), refreshing on the new distribution fixes the probe.
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src import config
from src.probe.train import make_probe


def load_set(sweep_path, labels_path):
    d = np.load(sweep_path)
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(labels_path)}
    X = d["X_mean"][:, config.LAYER, :]
    y = np.array([rows[i]["label"] for i in d["ids"]])
    return X, y


def main():
    Xo, yo = load_set(config.ACTIVATIONS_DIR / "sweep.npz",
                      config.LABELS_DIR / "labels.jsonl")
    Xs, ys = load_set(config.ACTIVATIONS_DIR / "shifted_sweep.npz",
                      config.LABELS_DIR / "shifted_labels.jsonl")
    print(f"ORIGINAL: {len(yo)} tasks ({yo.mean():.0%} in-band)")
    print(f"SHIFTED : {len(ys)} tasks ({ys.mean():.0%} in-band)\n")

    # (a) OLD probe: trained on ORIGINAL only, evaluated on the SHIFTED set
    old = make_probe().fit(Xo, yo)
    auc_old = roc_auc_score(ys, old.predict_proba(Xs)[:, 1])

    # (b) REFRESHED probe: ORIGINAL + half SHIFTED -> predict held-out SHIFTED half
    skf = StratifiedKFold(2, shuffle=True, random_state=0)
    preds = np.zeros(len(ys))
    for tr, te in skf.split(Xs, ys):
        probe = make_probe().fit(np.vstack([Xo, Xs[tr]]),
                                 np.concatenate([yo, ys[tr]]))
        preds[te] = probe.predict_proba(Xs[te])[:, 1]
    auc_refreshed = roc_auc_score(ys, preds)

    print("=" * 56)
    print(f"  OLD probe  on shifted distribution : AUC {auc_old:.3f}")
    print(f"  REFRESHED  on shifted distribution : AUC {auc_refreshed:.3f}")
    print("=" * 56)
    print(f"  refresh gain: {auc_refreshed - auc_old:+.3f}")
    print("  (positive = re-training on the generator's distribution closes the")
    print("   probe's blind spot that enabled reward hacking)")


if __name__ == "__main__":
    main()
