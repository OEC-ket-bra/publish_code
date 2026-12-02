"""Fig. 2, the conventions: what a run reads from its configs (:class:`Setup`) -- the target dx/dt = -y - z, dy/dt = x + a y,
dz/dt = b + z (x - c) with b of data.json and its sampling, the record of a point and the readout (rc.json), the measurement
of a point (classifier.json) -- and, from them, the target's record at one (a, c) (:meth:`Setup.record`) and its lambda_1, the
constant the classifier's gates scale with (:meth:`Setup.measure_lambda1_gate`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rcbif import analysis
from rcbif.classify import Thresholds, Windows
from rcbif.reference_map import BLOWUP, LYAPUNOV_REACH, ReferenceMap
from rcbif.systems import Rossler, integrate

# lambda_1 is small at the gate's point (about 0.07 per time unit), so its estimate needs a long run: this many time units
GATE_TIME_UNITS = 10000.0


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
    n_starts: int  # the rollout starts of a point of the target: evenly spaced rows of its record
    starts_per_vertex: int  # the rollout starts of a point of the RC: from each vertex's training states
    return_map: dict  # how the kind of a first-return map is read (classifier.json)
    sections: dict  # how long the section of a chaotic point is taken (classifier.json)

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
            starts_per_vertex=int(cl["starts_per_vertex"]),
            return_map=dict(cl["return_map"]),
            sections=dict(cl["sections"]),
        )

    def system(self, a, c):
        return Rossler(a=float(a), b=self.b, c=float(c))

    def record(self, a, c):
        """The target's record at (a, c): the series from ``start``, nothing discarded (it holds the departure from the inner
        equilibrium and the arrival on the attractor): warm-up + training + check rows; None when it leaves (not finite or
        beyond ``BLOWUP``)."""
        u = integrate(
            self.system(a, c), self.start, self.warm + self.rows + self.check, self.dt, substeps=self.substeps
        )
        return u if np.all(np.isfinite(u)) and float(np.max(np.abs(u))) < BLOWUP else None

    def measure_lambda1_gate(self, a, c, total_tu=GATE_TIME_UNITS):
        """Recompute the gate: the target's lambda_1 at (a, c) (classifier.json's ``lambda1_gate_at``) from the end of its record
        over ``total_tu`` time units, by the repository's routine (the time-dt map, its Jacobian by central differences, Benettin
        QR)."""
        u = self.record(a, c)
        ref = ReferenceMap(system=self.system(a, c), dt=self.dt, substeps=self.substeps, reach=LYAPUNOV_REACH)
        return float(
            analysis.lyapunov_spectrum(ref, u[-1], count=3, steps=int(round(total_tu / self.dt)))["per_time"][0]
        )
