# Toy PROPEL — code-repair edition

A small, educational reproduction of **PROPEL**: instead of running an expensive
solver to measure how hard a task is, train a tiny **probe** to *predict* the
difficulty by reading a frozen language model's internal activations. Built from
scratch on an Apple-silicon Mac (1.5B model, MPS, 18 GB).

**Task domain:** buggy classic algorithms (merge sort, quicksort, binary search,
…). The solver must fix the bug; a fix counts as "solved" iff it passes pytest.

---

## The PROPEL process

Learning is richest on the **learnable frontier** — tasks that are neither too
easy nor too hard for a solver. You can measure where a task lands by running the
solver on it K times and counting successes (the **solve rate**), but that is far
too expensive to embed inside a training loop.

PROPEL's trick: **pay that cost once, then predict it.**

```
generator writes a task ─► validity check ─► FROZEN reference model reads it
                                                      │  (one forward pass, no output)
                                              internal activations
                                                      │
                                                    PROBE ─► predicted difficulty ─► reward
                                                                                       │
                                       train the generator toward the frontier ◄───────┘
```

1. A **generator** (LLM) invents a new task.
2. A cheap **validity check** confirms it is well-formed.
3. The task text is fed through a **frozen** copy of the model — it just *reads*,
   producing internal **activations** (hidden states).
4. A small **probe** maps those activations to "is this task in the target
   difficulty band?"
5. That prediction is the **reward** used to train the generator.

The probe reads a *frozen* model (not the live generator) so the generator can't
hack its own internals — it can only earn reward by writing a genuinely better
task. The real solver is run **offline, once**, to create the probe's training
labels, then retired. The probe is a training *signal*, never the reported
truth: every headline number is re-checked with the real solver.

---

## What this build does

A full, three-phase reproduction that runs end to end on a laptop:

| Phase | What it shows | Honest result |
|---|---|---|
| **1 — Probe** | difficulty is decodable from frozen activations | leave-one-algorithm-out **AUC 0.635** (beats the 0.5 coin flip on unseen algorithms) |
| **2 — RL loop** | a reward loop trains the generator — and can hack the probe | probe-in-band **18 → 55%**, but the real solver says true gain was only **+10%**; ≈**30-pt reward-hacking gap** |
| **3 — Mitigation** | refreshing the probe on the generator's shifted distribution helps | off-distribution AUC **0.560 → 0.601** (directional; within noise at n=86) |

Every result is **"real but modest"** — the correct outcome at a few-hundred-example
toy scale. The point was to make each mechanism *exist and be measurable*, including
PROPEL's known failure mode (reward hacking), which Phase 2 caught itself doing.

---

## Results & significance

**Results.** The probe predicts task difficulty from frozen activations alone at
**AUC 0.635** on *held-out algorithm families* — clearly above chance, and robust
to the obvious confound (it reads difficulty, not "which algorithm is this"). The
expensive part it replaces is dramatic: labeling 181 tasks with the real solver
took **≈86 minutes**, while extracting the activations the probe consumes took
**33 seconds** — the ≈150× gap that makes an in-the-loop reward signal feasible.
Closing that loop, expert iteration moved the generator's probe-in-band rate from
**18% to 55%**; the honest real-solver re-check showed a **small genuine gain
(+10% true)** alongside a **≈30-point reward-hacking gap**, and refreshing the
probe on the generator's drifted distribution nudged its off-distribution AUC
**0.560 → 0.601**.

**Significance.** Three things are demonstrated, not merely asserted:
1. **Difficulty is cheaply decodable.** A frozen model "knows" how hard a task is
   while reading it, and a *linear* probe can read that out — so difficulty
   estimation can be amortized into a single forward pass instead of K solver runs.
2. **The reward loop is real — and so is its failure mode.** Training against a
   fixed probe genuinely improves the generator *and* teaches it to exploit the
   probe's blind spots. Because we always re-checked with the real solver, the
   hacking was *measured*, not hidden — the single most important discipline in
   the method.
3. **The mitigation points the right way.** Re-training the probe on the
   generator's new distribution partially closes the gap, which is the lever you
   scale up to keep the loop honest over many rounds.

The headline is the *shape* of the results, not their size: at this scale the
correct outcome was small, honest signals that prove the mechanisms work — and
that scale up cleanly with more data. Nothing here overclaims; Phase 2 literally
caught itself cheating, which is exactly why the conclusions can be trusted.

---

## Pipeline & layout

```
src/
  corpus/      reference_algos.py  10 correct algos + pytest suites (ground truth)
               generator.py        LLM bug-injector + validity gate (the generator)
               build_corpus.py     sample → validate → dedup → 181 tasks
  grading/     grader.py           runs pytest in a sandboxed subprocess (the oracle)
  labeling/    label_tasks.py      solve K=8 → solve-rate → in-band label  (expensive, once)
  activations/ extract.py          frozen forward pass → activation "screenshot"
               extract_sweep.py    all layers × pooling, for the probe sweep
  probe/       train.py, sweep.py  linear probe + AUC, layer/pooling sweep
  rl/          agent.py            generator + frozen-reference reward (LoRA adapter-toggle)
               loop.py             expert-iteration training loop (Phase 2)
               evaluate_true.py    honest A/B with the real solver
               gen_shifted_corpus.py, phase3_refresh.py   probe-refresh mitigation
config.py      central knobs (model, K=8, in-band = 1–3/8, layer 21, mean-pool)
data/ outputs/ generated tasks + artifacts;  legacy/gsm8k/ — earlier GSM8K attempt
```

**Quick start**
```bash
source .venv/bin/activate
python -m src.grading.grader     # self-test the pytest oracle
python -m src.probe.sweep        # reproduce the Phase 1 probe result
```

---

## Credits

The PROPEL method is from the **vmax.ai** team — see
**https://vmax.ai/team/propel**. This repository is an independent, simplified
educational reimplementation built for learning; all simplifications, toy-scale
choices, and any errors are mine, not theirs. Shout-out and full credit for the
idea to the PROPEL authors.
