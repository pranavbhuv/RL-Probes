"""
Component: labeling (the expensive step, code-repair version).

For each buggy task:
  1. Show the SOLVER the buggy code (NOT the tests) and ask it to fix it.
  2. Sample K fixes, grade each against the hidden pytest suite.
  3. solve_rate = n_pass / K ; label = 1 if BAND_LO <= n_pass <= BAND_HI.

Output: outputs/labels/labels.jsonl
  {"id","algo","difficulty_hint","k","n_pass","solve_rate","label"}

This is what PROPEL's probe will later stand in for. We pay it once, offline.
"""
import argparse
import json
import random
import time
from datetime import timedelta

from src import config
from src.corpus.generator import extract_code
from src.corpus.reference_algos import REFERENCE
from src.grading.grader import grade
from src.llm import chat, load


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fix_prompt(buggy_code: str):
    return [
        {"role": "system", "content":
            "You are an expert Python debugger. You are given a function that "
            "contains a single bug. Return the corrected function."},
        {"role": "user", "content":
            f"The following Python code has a bug. Fix it so it behaves "
            f"correctly. Return ONLY the corrected code in a single ```python "
            f"code block, with no explanation.\n\n```python\n{buggy_code}\n```"},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(config.TASKS_DIR / "tasks.jsonl"))
    ap.add_argument("--out", default=str(config.LABELS_DIR / "labels.jsonl"))
    ap.add_argument("--k", type=int, default=config.K)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--limit", type=int, default=0,
                    help="if >0, label a random stratified sample of this many "
                         "(seeded) for a trial run")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(args.tasks)]
    if args.limit and args.limit < len(tasks):
        random.seed(0)
        tasks = random.sample(tasks, args.limit)
    n = len(tasks)

    log(f"Device: {config.device()}")
    log(f"Loading solver {config.SOLVER_MODEL} ...")
    model, tok = load(config.SOLVER_MODEL)
    log(f"Labeling {n} tasks, K={args.k} fixes each ({n * args.k} generations).")
    log(f"In-band = {config.BAND_LO} <= n_pass <= {config.BAND_HI}.")
    log("=" * 70)

    out_f = open(args.out, "w")
    band = {"too_hard(<lo)": 0, "in_band": 0, "too_easy(>hi)": 0}
    n_in_band = 0
    run_start = time.time()

    for i, task in enumerate(tasks):
        ref = REFERENCE[task["algo"]]
        t0 = time.time()
        fixes = chat(model, tok, fix_prompt(task["buggy_code"]),
                     do_sample=True, temperature=args.temperature,
                     top_p=0.95, max_new_tokens=args.max_new_tokens,
                     num_return_sequences=args.k)

        n_pass = 0
        for j, out in enumerate(fixes):
            code = extract_code(out)
            ok = False
            if code:
                ok, _ = grade(code, ref["tests"], timeout=config.PYTEST_TIMEOUT)
            n_pass += int(ok)

        solve_rate = n_pass / args.k
        label = int(config.BAND_LO <= n_pass <= config.BAND_HI)
        n_in_band += label
        if n_pass < config.BAND_LO:
            band["too_hard(<lo)"] += 1; tag = "TOO HARD"
        elif n_pass > config.BAND_HI:
            band["too_easy(>hi)"] += 1; tag = "TOO EASY"
        else:
            band["in_band"] += 1; tag = "IN-BAND"

        out_f.write(json.dumps({
            "id": task["id"], "algo": task["algo"],
            "difficulty_hint": task["difficulty_hint"], "k": args.k,
            "n_pass": n_pass, "solve_rate": solve_rate, "label": label,
        }) + "\n")
        out_f.flush()

        elapsed = time.time() - run_start
        eta = timedelta(seconds=int(elapsed / (i + 1) * (n - i - 1)))
        log(f"[{i+1}/{n}] {task['algo']}/{task['difficulty_hint']}: "
            f"{n_pass}/{args.k} pass -> {tag} (label={label}) "
            f"| {time.time()-t0:.1f}s | in_band={n_in_band} | ETA {eta}")

    out_f.close()
    log("=" * 70)
    log(f"DONE in {timedelta(seconds=int(time.time()-run_start))}. "
        f"Wrote {n} labels to {args.out}")
    log(f"Band distribution: {band}")
    log(f"In-band: {n_in_band}/{n} = {n_in_band/n:.1%}")
    if n_in_band == 0:
        log("WARNING: no in-band tasks. Bugs too easy or too hard for solver.")


if __name__ == "__main__":
    main()
