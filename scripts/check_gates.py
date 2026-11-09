"""Recompute the two constants the classifier's gates scale with, by the repository's own Lyapunov routine, and compare them with the
values written in the package:

* Lorenz (lorenz_x.LAMBDA1_GATE = lorenz_full.LAMBDA1_GATE): the target's lambda_1 at rho = 28, dt 0.02, from the end of the rho = 28
  record over 1000 time units;
* Rossler (rossler_ac.LAMBDA1_GATE): the target's lambda_1 at (a, c) = (0.2, 5.7), dt 0.05, from the end of its record over 10000 time
  units (lambda_1 is about 0.07 there, so the run is long; about two minutes).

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
from rcbif import lorenz_x as L  # noqa: E402
from rcbif import rossler_ac as R  # noqa: E402

if __name__ == "__main__":
    v = L.measure_lambda1_gate()
    print(
        f"Lorenz lambda_1(rho = 28): measured {v:.6f}, constant {L.LAMBDA1_GATE:.6f}, difference {v - L.LAMBDA1_GATE:+.6f}",
        flush=True,
    )
    v = R.measure_lambda1_gate()
    print(
        f"Rossler lambda_1(0.2, 5.7): measured {v:.6f}, constant {R.LAMBDA1_GATE:.6f}, difference {v - R.LAMBDA1_GATE:+.6f}",
        flush=True,
    )
