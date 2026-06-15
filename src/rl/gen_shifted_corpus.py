"""
Phase 3, step 1: dump a corpus from the TRAINED generator (the shifted
distribution that the loop produced). Same JSONL format as the base corpus, so
we can reuse label_tasks and extract_sweep on it unchanged.
"""
import argparse
import json

from src import config
from src.corpus.generator import validate_and_clean
from src.corpus.reference_algos import REFERENCE
from src.rl.agent import Agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_algo", type=int, default=10)
    ap.add_argument("--adapter", default=str(config.PROBES_DIR.parent / "rl_adapter"))
    ap.add_argument("--out", default=str(config.TASKS_DIR / "shifted_tasks.jsonl"))
    args = ap.parse_args()

    print(f"Loading trained generator from {args.adapter}")
    agent = Agent(adapter_path=args.adapter)

    tasks, seen, tid = [], set(), 0
    for algo in REFERENCE:
        for code in agent.generate(algo, args.per_algo, use_adapter=True):
            clean, _ = validate_and_clean(code, REFERENCE[algo])
            if clean is None or clean in seen:
                continue
            seen.add(clean)
            tid += 1
            tasks.append({"id": tid, "algo": algo,
                          "entry": REFERENCE[algo]["entry"],
                          "difficulty_hint": "rl", "buggy_code": clean})
    with open(args.out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    print(f"wrote {len(tasks)} unique shifted tasks to {args.out}")


if __name__ == "__main__":
    main()
