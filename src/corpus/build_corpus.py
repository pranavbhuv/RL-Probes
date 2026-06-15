"""
Build a corpus of UNIQUE, valid buggy tasks by sampling the generator.

For each (algorithm x difficulty hint) we sample the generator `--samples`
times, push each candidate through the validity gate, and keep only ones whose
normalized code we haven't seen before (dedup). This measures the real yield:
how many distinct bugs the generator can produce before it repeats.

Output: data/tasks/tasks.jsonl, one task per line:
  {"id", "algo", "entry", "difficulty_hint", "buggy_code"}
(tests live in REFERENCE[algo], looked up by the labeler — no need to duplicate)
"""
import argparse
import json
import time

from src import config
from src.corpus.generator import _prompt, extract_code, validate_and_clean
from src.corpus.reference_algos import REFERENCE
from src.llm import chat, load

DIFFICULTIES = ["easy", "medium", "hard"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=8,
                    help="generations per (algorithm x difficulty)")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="higher = more diverse bugs")
    ap.add_argument("--out", default=str(config.TASKS_DIR / "tasks.jsonl"))
    args = ap.parse_args()

    log(f"Device: {config.device()}")
    log(f"Loading {config.SOLVER_MODEL} ...")
    model, tok = load(config.SOLVER_MODEL)

    total_attempts = len(REFERENCE) * len(DIFFICULTIES) * args.samples
    log(f"Sampling {args.samples}/cell -> {total_attempts} attempts across "
        f"{len(REFERENCE)} algos x {len(DIFFICULTIES)} difficulties.")
    log(f"Dedup on normalized code. Temperature={args.temperature}.")

    seen = set()                       # normalized buggy code already kept
    tasks = []
    stats = {"valid_new": 0, "duplicate": 0, "rejected": 0}
    per_algo = {a: 0 for a in REFERENCE}
    run_start = time.time()
    tid = 0

    for algo in REFERENCE:
        ref = REFERENCE[algo]
        for difficulty in DIFFICULTIES:
            for s in range(args.samples):
                out = chat(model, tok, _prompt(ref["code"], difficulty),
                           do_sample=True, temperature=args.temperature,
                           top_p=0.95, max_new_tokens=400)[0]
                clean, reason = validate_and_clean(extract_code(out), ref)

                if clean is None:
                    stats["rejected"] += 1
                    tag = f"REJECT ({reason})"
                elif clean in seen:
                    stats["duplicate"] += 1
                    tag = "dup"
                else:
                    seen.add(clean)
                    tid += 1
                    per_algo[algo] += 1
                    tasks.append({"id": tid, "algo": algo,
                                  "entry": ref["entry"],
                                  "difficulty_hint": difficulty,
                                  "buggy_code": clean})
                    stats["valid_new"] += 1
                    tag = f"KEEP #{tid}"

                done = stats["valid_new"] + stats["duplicate"] + stats["rejected"]
                log(f"  [{done}/{total_attempts}] {algo}/{difficulty}: {tag}")

    with open(args.out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")

    log("")
    log("=" * 70)
    log(f"DONE in {time.time() - run_start:.0f}s. "
        f"Wrote {len(tasks)} unique tasks to {args.out}")
    log(f"Yield: {stats}")
    log(f"Unique tasks per algorithm: {per_algo}")
    log("=" * 70)


if __name__ == "__main__":
    main()
