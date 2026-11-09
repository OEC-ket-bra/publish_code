"""The Rossler (a, c) plane (b = 0.2), fully observed: the conventions of the plane experiment (Fig. 2), its records and the training
of one readout.

* the target: dx/dt = -y - z, dy/dt = x + a y, dz/dt = b + z (x - c), b = 0.2; the time-dt map of :mod:`rcbif.systems`
  (DOP853, dt = 0.05, two substeps) produces every series; the record starts next to the origin at (0.5, 0, 0) and nothing is
  discarded (it holds the departure from the inner equilibrium and the arrival on the attractor): warm-up 100 rows, 6000
  training rows, 6000 check rows;
* the equilibria P1 (outer, x near c) and P2 (inner, the one the attractor winds around);
* the classifier's gates scale with the constant ``LAMBDA1_GATE`` = 0.071589, the target's lambda_1 at the textbook point
  (0.2, 5.7); the section is at the maxima of x;
* the windows: rollout 15231 steps (the last 7615 read), Lyapunov 20309 steps -- 27 and 72 Lyapunov times for the transient and
  the exponents, as for Lorenz; the tail read is 27 Lyapunov times (at least about 24 revolutions of 5.9 time units); an orbit that
  has not settled is followed for up to 3 more windows (2284 time units, about the budget of the Lorenz experiments, 1920);
* a point is measured by :func:`rcbif.sweep.measure_point` from 8 training starts (:mod:`rcbif.rossler_plane`).
"""

from __future__ import annotations

import numpy as np

from rcbif.classify import Thresholds
from rcbif.readout import drive_series, fit_readout
from rcbif.systems import Rossler, integrate
from rcbif.windows import Windows

B = 0.2
DT = 0.05
SUBSTEPS = 2
START = (0.5, 0.0, 0.0)
RECORD = dict(warm=100, rows=6000, check=6000)
WINDOWS = Windows(
    rollout_steps=15231, rollout_transient=7616, le_steps=20309, max_extensions=3
)  # an unsettled orbit is followed for up to 3 more windows (2284 tu; Lorenz: 16 x 120 = 1920 tu)
CHANNEL = 0  # the section: maxima of x
LAMBDA1_GATE = 0.071589  # the target's lambda_1 at (a, c) = (0.2, 5.7), dt 0.05
TEXTBOOK = (0.2, 5.7)
N_STARTS = 8


def system(a, c):
    return Rossler(a=float(a), b=B, c=float(c))


def thresholds():
    return Thresholds.for_lambda1(LAMBDA1_GATE)


def equilibria(a, c):
    """(P1, P2): the outer and the inner equilibrium (None when the saddle-node c^2 = 4ab has not happened)."""
    eq = system(a, c).equilibria()
    return (eq.get("outer"), eq.get("inner"))


def namer(a, c, reach):
    """Names a fixed point of a model of the point (a, c) by the target's equilibrium it stands for: 'P2' (inner), 'P1' (outer),
    or 'other' (farther than 5 % of the reach from both)."""
    p1, p2 = equilibria(a, c)

    def name(readout, others):
        r = np.asarray(readout, float)
        for nm, p in (("P2", p2), ("P1", p1)):
            if p is not None and float(np.linalg.norm(r - p)) < 0.05 * reach:
                return nm
        return "other"

    return name


def record(a, c, rec=RECORD):
    """The series from START (nothing discarded): warm-up + training + check rows; None when it leaves (not finite or |u| > 1e3)."""
    u = integrate(system(a, c), START, rec["warm"] + rec["rows"] + rec["check"], DT, substeps=SUBSTEPS)
    return u if np.all(np.isfinite(u)) and float(np.max(np.abs(u))) < 1e3 else None


def reach_of(series):
    """The largest per-coordinate extent of the training rows: the scale of the fitted attractor (the divergence rule's unit)."""
    return float(np.max(np.ptp(series, axis=0)))


def even_rows(n_rows, n=N_STARTS):
    return np.linspace(0, n_rows - 1, n).astype(int)


def train_single(res, a, c, u, rec=RECORD):
    """One readout at (a, c) from its record: teacher forcing from the zero state, the first ``warm`` rows wash it out, the next
    ``rows`` (state, next sample) pairs are fitted by least squares (no ridge, no intercept). Returns W_out, the fit's NRMSE,
    the reservoir states of every row after the warm-up (training and check), the record's rows they predict, and what the
    least-squares solve kept (:func:`rcbif.readout.fit_readout`)."""
    w, n = rec["warm"], rec["rows"]
    S = drive_series(res, u)[w:-1]
    T = u[w:]  # S[k] has seen u_0 .. u_{w+k-1} and predicts u_{w+k}
    w_out, info = fit_readout(S[:n], T[:n], 0.0)
    fit = float(np.sqrt(np.mean((S[:n] @ w_out.T - T[:n]) ** 2) / np.mean(np.var(T[:n], axis=0))))
    return w_out, fit, S, T, info


def measure_lambda1_gate(total_tu=10000.0):
    """Recompute the gate: the target's lambda_1 at the textbook point (0.2, 5.7) from the end of its record (from START, warm-up +
    training + check rows) over ``total_tu`` time units, by the repository's routine (the time-dt map, its Jacobian by central
    differences, Benettin QR). lambda_1 is small here (about 0.07), so the estimate needs a long run."""
    from rcbif import analysis
    from rcbif.reference_map import ReferenceMap

    u = record(*TEXTBOOK)
    ref = ReferenceMap(systems=[system(*TEXTBOOK)], weights=[1.0], dt=DT, substeps=SUBSTEPS, reach=40.0)
    return float(analysis.lyapunov_spectrum(ref, 1.0, u[-1], count=3, steps=int(round(total_tu / DT)))["per_time"][0])
