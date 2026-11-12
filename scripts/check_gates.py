"""Recompute the two constants the classifier's gates scale with (``lambda1_gate`` of classifier.json), by the repository's own
Lyapunov routine, and compare them with the configs:

* Lorenz (configs/lorenz_partial_observe; lorenz_full_observe uses the same constant): the target's lambda_1 at ``lambda1_gate_at``
  rho = 28, dt 0.02, from the end of the attractor record over 1000 time units;
* Rossler (configs/rossler_full_observe): the target's lambda_1 at ``lambda1_gate_at`` (a, c) = (0.2, 5.7), dt 0.05, from the end of
  its record over 10000 time units (lambda_1 is about 0.07 there, so the run is long; about two minutes).

A recomputation agrees with the constant to the spread of a finite-time estimate, not to the last digit: the constants are fixed, and
the gates are 10 % and 2 % of them.
    python scripts/check_gates.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcbif.io import REPO, load_group  # noqa: E402
from rcbif.lorenz_partial_observe.setup import Setup as LorenzSetup  # noqa: E402
from rcbif.rossler_full_observe.setup import Setup as RosslerSetup  # noqa: E402
from rcbif.rossler_full_observe.train_point import measure_lambda1_gate  # noqa: E402

if __name__ == "__main__":
    cfg = load_group(REPO / "configs" / "lorenz_partial_observe")
    at, gate = cfg["classifier"]["lambda1_gate_at"], float(cfg["classifier"]["lambda1_gate"])
    v = LorenzSetup.from_config(cfg).measure_lambda1_gate(at["rho"])
    print(
        f"Lorenz lambda_1(rho = {at['rho']:g}): measured {v:.6f}, constant {gate:.6f}, difference {v - gate:+.6f}",
        flush=True,
    )
    cfg = load_group(REPO / "configs" / "rossler_full_observe")
    at, gate = cfg["classifier"]["lambda1_gate_at"], float(cfg["classifier"]["lambda1_gate"])
    v = measure_lambda1_gate(RosslerSetup.from_config(cfg), at["a"], at["c"])
    print(
        f"Rossler lambda_1({at['a']:g}, {at['c']:g}): measured {v:.6f}, constant {gate:.6f}, difference {v - gate:+.6f}",
        flush=True,
    )
