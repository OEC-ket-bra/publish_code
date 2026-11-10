"""The Rossler (a, c) plane, fully observed (Fig. 2): its conventions (:class:`Setup`, read from the configs), the equilibria and
their names, the record of a point and the training of one readout.

* the target: dx/dt = -y - z, dy/dt = x + a y, dz/dt = b + z (x - c), b of data.json; its time-dt map (:mod:`rcbif.systems`)
  produces every series; the record starts at ``start`` (rc.json) and nothing is discarded (it holds the departure from the inner
  equilibrium and the arrival on the attractor): warm-up, training and check rows;
* the equilibria P1 (outer, x near c) and P2 (inner, the one the attractor winds around);
* a point is measured by :func:`rcbif.sweep.measure_point` with the settings of classifier.json (:mod:`rcbif.rossler_plane`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rcbif.classify import Thresholds
from rcbif.readout import drive_series, fit_readout
from rcbif.systems import Rossler, integrate
from rcbif.windows import Windows


@dataclass(frozen=True)
class Setup:
    """The conventions of a Fig. 2 run, read from its configs: the target and its sampling (data.json), the record of a point and the
    readout (rc.json), and the measurement of a point (classifier.json)."""

    b: float
    dt: float
    substeps: int
    start: tuple
    warm: int
    rows: int
    check: int
    ridge: float
    rcond: float | None
    windows: Windows
    th: Thresholds
    channel: int  # the coordinate whose maxima make the section
    n_starts: int  # the rollout starts of a point: evenly spaced rows of the training states

    @staticmethod
    def from_config(cfg: dict) -> "Setup":
        data, rc, cl = cfg["data"], cfg["rc"], cfg["classifier"]
        return Setup(
            b=float(data["b"]),
            dt=float(data["dt"]),
            substeps=int(data["substeps"]),
            start=tuple(float(v) for v in rc["records"]["start"]),
            warm=int(rc["records"]["warm"]),
            rows=int(rc["records"]["rows"]),
            check=int(rc["records"]["check"]),
            ridge=float(rc["readout"]["ridge"]),
            rcond=rc["readout"]["rcond"],
            windows=Windows.from_config(cl["windows"]),
            th=Thresholds.from_config(cl),
            channel="xyz".index(cl["section"]),
            n_starts=int(cl["n_starts"]),
        )

    def system(self, a, c):
        return Rossler(a=float(a), b=self.b, c=float(c))


def equilibria(setup: Setup, a, c):
    """(P1, P2): the outer and the inner equilibrium (None when the saddle-node c^2 = 4ab has not happened)."""
    eq = setup.system(a, c).equilibria()
    return (eq.get("outer"), eq.get("inner"))


def namer(setup: Setup, a, c, reach):
    """Names a fixed point of a model of the point (a, c) by the target's equilibrium it stands for: 'P2' (inner), 'P1' (outer),
    or 'other' (farther than 5 % of the reach from both)."""
    p1, p2 = equilibria(setup, a, c)

    def name(readout, others):
        r = np.asarray(readout, float)
        for nm, p in (("P2", p2), ("P1", p1)):
            if p is not None and float(np.linalg.norm(r - p)) < 0.05 * reach:
                return nm
        return "other"

    return name


def record(setup: Setup, a, c):
    """The series from ``start`` (nothing discarded): warm-up + training + check rows; None when it leaves (not finite or
    |u| > 1e3)."""
    u = integrate(
        setup.system(a, c), setup.start, setup.warm + setup.rows + setup.check, setup.dt, substeps=setup.substeps
    )
    return u if np.all(np.isfinite(u)) and float(np.max(np.abs(u))) < 1e3 else None


def reach_of(series):
    """The largest per-coordinate extent of the training rows: the scale of the fitted attractor (the divergence rule's unit)."""
    return float(np.max(np.ptp(series, axis=0)))


def even_rows(n_rows, n):
    return np.linspace(0, n_rows - 1, n).astype(int)


def train_single(setup: Setup, res, u):
    """One readout from a record: teacher forcing from the zero state, the first ``warm`` rows wash it out, the next ``rows``
    (state, next sample) pairs are fitted by least squares. Returns W_out, the fit's NRMSE, the reservoir states of every row after
    the warm-up (training and check), the record's rows they predict, and what the least-squares solve kept
    (:func:`rcbif.readout.fit_readout`)."""
    w, n = setup.warm, setup.rows
    S = drive_series(res, u)[w:-1]
    T = u[w:]  # S[k] has seen u_0 .. u_{w+k-1} and predicts u_{w+k}
    w_out, info = fit_readout(S[:n], T[:n], setup.ridge, setup.rcond)
    fit = float(np.sqrt(np.mean((S[:n] @ w_out.T - T[:n]) ** 2) / np.mean(np.var(T[:n], axis=0))))
    return w_out, fit, S, T, info


def measure_lambda1_gate(setup: Setup, a, c, total_tu=10000.0):
    """Recompute the gate: the target's lambda_1 at (a, c) (classifier.json's ``lambda1_gate_at``) from the end of its record over
    ``total_tu`` time units, by the repository's routine (the time-dt map, its Jacobian by central differences, Benettin QR).
    lambda_1 is small here (about 0.07), so the estimate needs a long run."""
    from rcbif import analysis
    from rcbif.reference_map import ReferenceMap

    u = record(setup, a, c)
    ref = ReferenceMap(systems=[setup.system(a, c)], weights=[1.0], dt=setup.dt, substeps=setup.substeps, reach=40.0)
    return float(
        analysis.lyapunov_spectrum(ref, 1.0, u[-1], count=3, steps=int(round(total_tu / setup.dt)))["per_time"][0]
    )
