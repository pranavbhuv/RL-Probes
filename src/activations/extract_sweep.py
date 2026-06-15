"""
Extract activations from ALL layers, with two pooling strategies, so we can
sweep for where (if anywhere) difficulty is decodable.

A single forward pass already computes every layer's hidden states; we just keep
them all instead of one. For each task and each layer we store:
  - last-token vector
  - mean-pooled-over-tokens vector

Output: outputs/activations/sweep.npz
  ids    : (N,)
  X_last : (N, L, H)
  X_mean : (N, L, H)
"""
import argparse
import json
import time

import numpy as np
import torch

from src import config
from src.labeling.label_tasks import fix_prompt
from src.llm import load


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(config.TASKS_DIR / "tasks.jsonl"))
    ap.add_argument("--out", default=str(config.ACTIVATIONS_DIR / "sweep.npz"))
    args = ap.parse_args()
    tasks = [json.loads(l) for l in open(args.tasks)]
    log(f"Loading FROZEN reference {config.REFERENCE_MODEL} ...")
    model, tok = load(config.REFERENCE_MODEL, output_hidden_states=True)

    ids, last_all, mean_all = [], [], []
    t0 = time.time()
    for i, task in enumerate(tasks):
        text = tok.apply_chat_template(fix_prompt(task["buggy_code"]),
                                       tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**inputs)
        # hidden_states: tuple length L of (1, T, H)
        hs = torch.stack(out.hidden_states, dim=0)[:, 0]   # (L, T, H)
        last_all.append(hs[:, -1, :].float().cpu().numpy())     # (L, H)
        mean_all.append(hs.mean(dim=1).float().cpu().numpy())   # (L, H)
        ids.append(task["id"])
        if (i + 1) % 25 == 0 or i + 1 == len(tasks):
            log(f"  {i+1}/{len(tasks)} done")

    X_last = np.stack(last_all).astype(np.float32)
    X_mean = np.stack(mean_all).astype(np.float32)
    out_path = args.out
    np.savez(out_path, ids=np.array(ids), X_last=X_last, X_mean=X_mean)
    log(f"Saved last={X_last.shape} mean={X_mean.shape} -> {out_path} "
        f"in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
