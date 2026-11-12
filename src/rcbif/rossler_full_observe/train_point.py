"""Fig. 2, the training-point model: the record of the target at one (a, c) -- it starts at ``start`` (rc.json) and nothing is
discarded (it holds the departure from the inner equilibrium and the arrival on the attractor): warm-up, training and check
rows -- and the readout fitted on it. Also the target's lambda_1 the classifier's gate is set from.
"""

from __future__ import annotations

import numpy as np

from rcbif import analysis
from rcbif.reference_map import BLOWUP, LYAPUNOV_REACH, ReferenceMap
from rcbif.rossler_full_observe.setup import Setup
from rcbif.run_reservoir import drive, fit
from rcbif.systems import integrate


def record(setup: Setup, a, c):
    """The series from ``start`` (nothing discarded): warm-up + training + check rows; None when it leaves (not finite or
    beyond ``BLOWUP``)."""
    u = integrate(
        setup.system(a, c), setup.start, setup.warm + setup.rows + setup.check, setup.dt, substeps=setup.substeps
    )
    return u if np.all(np.isfinite(u)) and float(np.max(np.abs(u))) < BLOWUP else None


def train(setup: Setup, res, u):
    """One readout from a record: teacher forcing from the zero state, the first ``warm`` rows wash it out, the next ``rows``
    (state, next sample) pairs are fitted by least squares. Returns W_out, the fit's NRMSE, the reservoir states of every row after
    the warm-up (training and check), the record's rows they predict, and what the least-squares solve kept
    (:func:`rcbif.run_reservoir.fit`)."""
    w, n = setup.warm, setup.rows
    S = drive(res, u)[w:-1]
    T = u[w:]  # S[k] has seen u_0 .. u_{w+k-1} and predicts u_{w+k}
    w_out, nrmse, _, _, info = fit([(S[:n], T[:n])], setup.ridge, setup.rcond)
    return w_out, nrmse, S, T, info


def measure_lambda1_gate(setup: Setup, a, c, total_tu=10000.0):
    """Recompute the gate: the target's lambda_1 at (a, c) (classifier.json's ``lambda1_gate_at``) from the end of its record over
    ``total_tu`` time units, by the repository's routine (the time-dt map, its Jacobian by central differences, Benettin QR).
    lambda_1 is small here (about 0.07), so the estimate needs a long run."""
    u = record(setup, a, c)
    ref = ReferenceMap(system=setup.system(a, c), dt=setup.dt, substeps=setup.substeps, reach=LYAPUNOV_REACH)
    return float(analysis.lyapunov_spectrum(ref, u[-1], count=3, steps=int(round(total_tu / setup.dt)))["per_time"][0])
