"""Fig. 3, the conventions: what a run reads from its configs (:class:`Setup`) -- the target and its sampling (data.json), the
record a training-point model is trained and checked on and the readout (rc.json), the measurement of a point, the events and
the class of a route (classifier.json) -- and the target's own records and exponents.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rcbif import analysis
from rcbif.classify import Thresholds, Windows
from rcbif.reference_map import LYAPUNOV_REACH, ReferenceMap
from rcbif.systems import Lorenz, integrate

# the coordinates of (x, y, z) a model is given and reads out: x alone
N_OBSERVED = 1
# the record that tells whether the target is on its chaotic attractor (Setup.attractor_regime) is this many times
# settled_rows long, after the transient: the window tested is its last settled_rows samples, so the orbit runs as long again
# before that window
REGIME_RECORD_WINDOWS = 2


@dataclass(frozen=True)
class Setup:
    """The conventions of a Fig. 3 run, read from its configs: the target and its sampling (data.json), the record the
    training-point models are trained and checked on and the readout (rc.json), and the measurement of a point, the events and
    the class of a route (classifier.json)."""

    sigma: float
    beta: float
    dt: float
    substeps: int
    # the target's end of chaos going down, r_A (data.json's ``end_of_chaos``, from the literature): its chaotic attractor
    # exists from there up (the reference of a route's class)
    rho_chaos_end: float
    attractor_start: tuple  # the start of the target's record
    attractor_transient_tu: float  # the time units dropped before a record on the attractor
    warm: int  # the rows of a record that wash the reservoir out
    rows: int  # the training rows
    check: int  # the rows after them, on which the prediction is checked
    truth_tu: float  # the time units the target's exponents at a training point are read over
    ridge: float
    rcond: float | None
    windows: Windows
    th: Thresholds
    channel: int  # the coordinate whose maxima make the section: the loop reads out x alone
    n_starts: int  # the rollout starts of a point: evenly spaced rows of the training states (of the target's record)
    transient_steps: int  # the long-transient test of every chaotic attractor, in map steps (0: off)
    separatrix: dict  # delta and horizon of the separatrix method
    # the origin's pitchfork: a stable fixed point on each side of it, nearer than this times the state scale (in state space)
    pitchfork_radius: float
    lambda1_floor: float  # a Lyapunov time is taken from a lambda_1 no smaller than this
    gate_time_units: float  # the time units the gate is recomputed over (scripts/check_gates.py)
    # an x series of the target whose last settled_rows samples swing by less than settled_swing has settled
    settled_rows: int
    settled_swing: float
    reproduction: dict  # the limits within which a training-point model reproduces its training point
    chaos_end_tol: float  # the route's class: how far from rho_chaos_end the model's chaos may end

    @staticmethod
    def from_config(cfg: dict) -> "Setup":
        data, rc, cl = cfg["data"], cfg["rc"], cfg["classifier"]
        rec = rc["records"]
        if cl["section"] != "x":
            raise ValueError(f"section {cl['section']!r}: a Fig. 3 loop reads out x alone, so the section is on x")
        return Setup(
            sigma=float(data["sigma"]),
            beta=float(data["beta"]),
            dt=float(data["dt"]),
            substeps=int(data["substeps"]),
            rho_chaos_end=float(data["end_of_chaos"]),
            attractor_start=tuple(float(v) for v in rec["attractor_start"]),
            attractor_transient_tu=float(rec["attractor_transient_tu"]),
            warm=int(rec["warm"]),
            rows=int(rec["rows"]),
            check=int(rec["check"]),
            truth_tu=float(rec["truth_tu"]),
            ridge=float(rc["readout"]["ridge"]),
            rcond=rc["readout"]["rcond"],
            windows=Windows.from_config(cl["windows"]),
            th=Thresholds.from_config(cl),
            channel=0,
            n_starts=int(cl["n_starts"]),
            transient_steps=int(round(float(cl["transient_check_tu"]) / float(data["dt"]))),
            separatrix=cl["separatrix"],
            pitchfork_radius=float(cl["events"]["pitchfork_radius"]),
            lambda1_floor=float(cl["lambda1_floor"]),
            gate_time_units=float(cl["lambda1_gate_at"]["time_units"]),
            settled_rows=int(cl["settled"]["rows"]),
            settled_swing=float(cl["settled"]["swing"]),
            reproduction=cl["reproduction"],
            chaos_end_tol=float(cl["routes"]["chaos_end_tolerance"]),
        )

    # ------------------------------------------------------------------------------------------------------------- the target
    @property
    def rho_hopf(self):
        """The subcritical Hopf bifurcation of C+- (24.7368 at sigma = 10, beta = 8/3)."""
        s, b = self.sigma, self.beta
        return s * (s + b + 3.0) / (s - b - 1.0)

    def system(self, rho):
        return Lorenz(sigma=self.sigma, rho=float(rho), beta=self.beta)

    def record(self, rho, n, transient=0.0):
        """n samples dt apart of the target's orbit from ``attractor_start`` after discarding ``transient`` time units."""
        return integrate(
            self.system(rho),
            np.asarray(self.attractor_start, float),
            int(n),
            self.dt,
            transient=float(transient),
            substeps=self.substeps,
        )

    def attractor_record(self, rho, n):
        """n samples of the target after its transient: on the attractor, where there is one."""
        return self.record(rho, n, transient=self.attractor_transient_tu)

    def on_attractor(self, x):
        """Whether an x series of the target is still moving at its end: on an attractor, not settling on C+-."""
        return bool(np.ptp(np.asarray(x, float)[-self.settled_rows :]) >= self.settled_swing)

    def attractor_regime(self, rho):
        """True when the target has a chaotic attractor at rho (rho not below ``rho_chaos_end``) and its record is on it."""
        if rho < self.rho_chaos_end:
            return False
        return self.on_attractor(self.attractor_record(rho, REGIME_RECORD_WINDOWS * self.settled_rows)[:, 0])

    def true_lyapunov(self, rho, u0, total_tu):
        """The target's three Lyapunov exponents per time unit from u0 over ``total_tu`` time units
        (:func:`rcbif.analysis.lyapunov_spectrum` on its time-dt map)."""
        ref = ReferenceMap(system=self.system(rho), dt=self.dt, substeps=self.substeps, reach=LYAPUNOV_REACH)
        le = analysis.lyapunov_spectrum(ref, np.asarray(u0, float), count=3, steps=int(round(total_tu / self.dt)))
        return [float(v) for v in le["per_time"]]

    def measure_lambda1_gate(self, rho):
        """Recompute the gate: the target's lambda_1 at rho from the end of the attractor record (warm-up, training and check
        rows) over ``gate_time_units``."""
        rec = self.attractor_record(rho, self.warm + self.rows + self.check)
        return self.true_lyapunov(rho, rec[-1], total_tu=self.gate_time_units)[0]
