"""
Component 2.4: the honest evaluation.

The training loop optimized the PROBE's opinion. Here we ask the REAL solver.
For both the TRAINED generator (adapters on) and the BASE generator (adapters
off) we:
  - generate valid tasks (recording each task's probe score)
  - run the actual K=8 + pytest labeling -> TRUE in-band rate
and compare. The gap between probe-in-band and true-in-band = how much of the
training "win" was real vs. fooling a 0.635-AUC probe.
"""
import argparse
import random
import time

import numpy as np

from src import config
from src.corpus.generator import extract_code
from src.corpus.reference_algos import REFERENCE
from src.grading.grader import grade
from src.labeling.label_tasks import fix_prompt
from src.llm import chat
from src.rl.agent import Agent


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def collect_valid(agent, per_algo, use_adapter):
    """Generate and keep valid (algo, clean_code, probe_score) triples."""
    out = []
    for algo in REFERENCE:
        for code in agent.generate(algo, per_algo, use_adapter=use_adapter):
            r, clean = agent.reward(code, algo)      # validity-gated probe score
            if clean is not None:
                out.append((algo, clean, r))
    return out


def true_label(agent, algo, code, k):
    """Run the real solver (base model) K times; return n_pass."""
    ref = REFERENCE[algo]
    with agent.model.disable_adapter():              # solver = frozen base
        fixes = chat(agent.model, agent.tok, fix_prompt(code),
                     do_sample=True, temperature=0.7, top_p=0.95,
                     max_new_tokens=320, num_return_sequences=k)
    n_pass = 0
    for f in fixes:
        c = extract_code(f)
        if c and grade(c, ref["tests"], timeout=config.PYTEST_TIMEOUT)[0]:
            n_pass += 1
    return n_pass


def assess(agent, name, per_algo, n_label, k):
    log(f"[{name}] generating...")
    pool = collect_valid(agent, per_algo, use_adapter=(name == "trained"))
    random.shuffle(pool)
    pool = pool[:n_label]
    log(f"[{name}] labeling {len(pool)} valid tasks with real solver (K={k})...")

    probe_in, true_in = [], []
    for i, (algo, code, pscore) in enumerate(pool):
        n_pass = true_label(agent, algo, code, k)
        true_in.append(int(config.BAND_LO <= n_pass <= config.BAND_HI))
        probe_in.append(int(pscore > 0.5))
        log(f"    [{name} {i+1}/{len(pool)}] {algo}: n_pass={n_pass} "
            f"true_in={true_in[-1]} probe_in={probe_in[-1]}")
    return np.mean(probe_in), np.mean(true_in), len(pool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_algo", type=int, default=4)
    ap.add_argument("--n_label", type=int, default=20)
    ap.add_argument("--k", type=int, default=config.K)
    ap.add_argument("--adapter", default=str(config.PROBES_DIR.parent / "rl_adapter"))
    args = ap.parse_args()
    random.seed(0)

    log(f"Loading trained adapter from {args.adapter}")
    agent = Agent(adapter_path=args.adapter)

    pb_base, tr_base, n_b = assess(agent, "base", args.per_algo, args.n_label, args.k)
    pb_tr, tr_tr, n_t = assess(agent, "trained", args.per_algo, args.n_label, args.k)

    print("\n" + "=" * 64)
    print(f"{'generator':>10} {'probe-in-band':>14} {'TRUE-in-band':>14} {'n':>4}")
    print("-" * 64)
    print(f"{'base':>10} {pb_base:>13.0%} {tr_base:>14.0%} {n_b:>4}")
    print(f"{'trained':>10} {pb_tr:>13.0%} {tr_tr:>14.0%} {n_t:>4}")
    print("=" * 64)
    print(f"probe says training gained: {pb_tr - pb_base:+.0%}")
    print(f"REAL solver says it gained: {tr_tr - tr_base:+.0%}  <- the honest number")
    gap = (pb_tr - pb_base) - (tr_tr - tr_base)
    print(f"reward-hacking gap (probe gain - true gain): {gap:+.0%}")


if __name__ == "__main__":
    main()
