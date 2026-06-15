"""
Component 2.1: the reward function.

reward(buggy_code, algo) = P(in-band) from the probe, reading the FROZEN
reference model's activation of the task. A validity gate runs first: a task
that doesn't parse / changes the function set / still passes its tests earns 0.

The frozen reference is the anti-reward-hack guarantee: as the generator trains
and its weights drift, the reward still comes from this unchanging model reading
the generated TEXT, so reward can only be earned by writing a better task.
"""
import joblib
import numpy as np
import torch

from src import config
from src.corpus.generator import validate_and_clean
from src.corpus.reference_algos import REFERENCE
from src.labeling.label_tasks import fix_prompt
from src.llm import load


class RewardModel:
    def __init__(self):
        # FROZEN reference (eval + no_grad everywhere); never trained.
        self.model, self.tok = load(config.REFERENCE_MODEL,
                                    output_hidden_states=True)
        self.probe = joblib.load(config.PROBES_DIR / "probe.joblib")

    def _activation(self, buggy_code: str) -> np.ndarray:
        text = self.tok.apply_chat_template(
            fix_prompt(buggy_code), tokenize=False, add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model(**inputs)
        hs = torch.stack(out.hidden_states, dim=0)[:, 0]   # (L, T, H)
        if config.POOLING == "mean":
            vec = hs[config.LAYER].mean(dim=0)
        else:
            vec = hs[config.LAYER][-1]
        return vec.float().cpu().numpy()[None, :]          # (1, H)

    def probe_score(self, buggy_code: str) -> float:
        """P(in-band) from the probe — no validity gate (raw probe read)."""
        return float(self.probe.predict_proba(self._activation(buggy_code))[0, 1])

    def reward(self, buggy_code: str, algo: str) -> tuple[float, str]:
        """Validity-gated reward. Invalid -> (0.0, reason)."""
        clean, reason = validate_and_clean(buggy_code, REFERENCE[algo])
        if clean is None:
            return 0.0, f"invalid:{reason}"
        return self.probe_score(clean), "ok"


# --- sanity test: in-band tasks should score higher reward than out-of-band ---
if __name__ == "__main__":
    import json

    tasks = {json.loads(l)["id"]: json.loads(l)
             for l in open(config.TASKS_DIR / "tasks.jsonl")}
    labels = {json.loads(l)["id"]: json.loads(l)
              for l in open(config.LABELS_DIR / "labels.jsonl")}

    print("Loading reward model (frozen reference + probe)...")
    rm = RewardModel()

    in_scores, out_scores = [], []
    for tid, t in tasks.items():
        s = rm.probe_score(t["buggy_code"])
        (in_scores if labels[tid]["label"] == 1 else out_scores).append(s)

    in_scores, out_scores = np.array(in_scores), np.array(out_scores)
    print(f"\nin-band  tasks (n={len(in_scores):3d}): mean reward {in_scores.mean():.3f}")
    print(f"out-band tasks (n={len(out_scores):3d}): mean reward {out_scores.mean():.3f}")
    print(f"separation: {in_scores.mean() - out_scores.mean():+.3f} "
          f"(positive = probe rewards in-band tasks more, as it should)")
