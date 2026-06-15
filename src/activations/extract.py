"""
Component: activation extraction (the "screenshot").

For each task, feed the SAME fix-prompt the solver saw through the FROZEN
reference model in a single forward pass (no generation), and grab the
last-token hidden state from a middle layer. That vector is the probe's input.

Output: outputs/activations/activations.npz with
  ids : (N,) task ids
  X   : (N, hidden) float32 activation vectors   (aligned to ids)
"""
import json
import time

import numpy as np
import torch

from src import config
from src.labeling.label_tasks import fix_prompt  # identical task framing
from src.llm import load


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    tasks = [json.loads(l) for l in open(config.TASKS_DIR / "tasks.jsonl")]
    log(f"Device: {config.device()}")
    log(f"Loading FROZEN reference {config.REFERENCE_MODEL} "
        f"(output_hidden_states=True) ...")
    model, tok = load(config.REFERENCE_MODEL, output_hidden_states=True)
    log(f"Extracting layer-{config.LAYER} last-token activations for "
        f"{len(tasks)} tasks.")

    ids, X = [], []
    t0 = time.time()
    for i, task in enumerate(tasks):
        text = tok.apply_chat_template(fix_prompt(task["buggy_code"]),
                                       tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**inputs)              # single forward pass, no generation
        vec = out.hidden_states[config.LAYER][0, -1, :].float().cpu().numpy()
        ids.append(task["id"])
        X.append(vec)
        if (i + 1) % 25 == 0 or i + 1 == len(tasks):
            log(f"  {i+1}/{len(tasks)} done")

    X = np.stack(X).astype(np.float32)
    out_path = config.ACTIVATIONS_DIR / "activations.npz"
    np.savez(out_path, ids=np.array(ids), X=X)
    log(f"Saved {X.shape} activations to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
