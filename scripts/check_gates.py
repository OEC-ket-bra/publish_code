"""Recompute the constant the classifier's gates scale with, by the repository's own Lyapunov routine, and compare it with the
value written in the package (lorenz_x.LAMBDA1_GATE: the Lorenz target's lambda_1 at rho = 28, dt 0.02, from the end of the
rho = 28 record over 1000 time units).
    python scripts/check_gates.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcbif import lorenz_x as L  # noqa: E402

if __name__ == "__main__":
    v = L.measure_lambda1_gate()
    print(f"Lorenz lambda_1(rho = 28): measured {v:.6f}, constant {L.LAMBDA1_GATE:.6f}, difference {v - L.LAMBDA1_GATE:+.6f}")
