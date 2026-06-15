"""Central configuration: one place for the knobs everything else reads."""
from pathlib import Path

import torch

# ----- paths ----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TASKS_DIR = DATA / "tasks"
OUTPUTS = ROOT / "outputs"
LABELS_DIR = OUTPUTS / "labels"
ACTIVATIONS_DIR = OUTPUTS / "activations"
PROBES_DIR = OUTPUTS / "probes"

for _d in (TASKS_DIR, LABELS_DIR, ACTIVATIONS_DIR, PROBES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----- models ---------------------------------------------------------------
# Coder variant: same 1.5B size / RAM footprint, much better at code repair.
SOLVER_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REFERENCE_MODEL = SOLVER_MODEL  # the frozen copy the probe reads (same weights)

# ----- labeling knobs -------------------------------------------------------
K = 8                 # solver attempts per task
BAND_LO, BAND_HI = 1, 3   # in-band (label=1) if BAND_LO <= n_pass <= BAND_HI
PYTEST_TIMEOUT = 10   # seconds per attempt (kills infinite loops)

# ----- activation knobs -----------------------------------------------------
# Chosen empirically via src/probe/sweep.py: mean-pooling at layer 21 gave the
# best leave-one-algo-out AUC (0.635), i.e. difficulty that generalizes across
# algorithms. (Initial guess layer 14 + last-token was confounded: LOAO 0.420.)
LAYER = 21
POOLING = "mean"      # "mean" (pool over tokens) beat "last" (last-token)


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"
