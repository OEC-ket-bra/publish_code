"""Fig. 3, the conventions: what a run reads from its configs (:class:`Setup`), and the target at a rho.

* the target (data.json): the Lorenz system, rho the parameter, its time-dt map (:mod:`rcbif.systems`) produces every series; the
  attractor record starts from ``attractor_start`` after ``attractor_transient_tu`` time units (rc.json);
* the target's Lyapunov exponents: :func:`rcbif.analysis.lyapunov_spectrum` on the reference map, the one routine the closed loop
  is measured with as well;
* the classifier's gates (classifier.json) scale with ``lambda1_gate``, the target's lambda_1 at ``lambda1_gate_at``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rcbif import analysis
from rcbif.classify import Thresholds, Windows
from rcbif.reference_map import LYAPUNOV_REACH, ReferenceMap
from rcbif.systems import Lorenz, integrate


# an x series of the target whose last SETTLED_ROWS samples swing by less than SETTLED_SWING has settled on C+-
SETTLED_ROWS = 1000
SETTLED_SWING = 1e-2


@dataclass(frozen=True)
class Setup:
    """The conventions of a Fig. 3 run, read from its configs: the target (data.json), the record the training-point models are trained
    and checked on and the readout (rc.json), and the measurement of a point and the route's class (classifier.json)."""

    sigma: float
    beta: float
    dt: float
    substeps: int
    end_of_chaos: float  # the target's chaotic attractor exists above this (going down)
    attractor_start: tuple
    attractor_transient_tu: float
    records: dict  # warm_attractor, rows, check, truth_tu, long_tail
    ridge: float
    rcond: float | None
    windows: Windows
    classifier: dict
    channel: int
    n_starts: int
    lambda1_gate: float
    lambda1_floor: float
    transient_steps: int
    chaos_end_tol: float

    @staticmethod
    def from_config(cfg: dict) -> "Setup":
        data, rc, cl = cfg["data"], cfg["rc"], cfg["classifier"]
        rec = rc["records"]
        return Setup(
            sigma=float(data["sigma"]),
            beta=float(data["beta"]),
            dt=float(data["dt"]),
            substeps=int(data["substeps"]),
            end_of_chaos=float(data["end_of_chaos"]),
            attractor_start=tuple(float(v) for v in rec["attractor_start"]),
            attractor_transient_tu=float(rec["attractor_transient_tu"]),
            records={k: rec[k] for k in ("warm_attractor", "rows", "check", "truth_tu", "long_tail")},
            ridge=float(rc["readout"]["ridge"]),
            rcond=rc["readout"]["rcond"],
            windows=Windows.from_config(cl["windows"]),
            classifier=cl,
            channel=["x"].index(cl["section"]),  # the loop observes x alone: the section is on its one output
            n_starts=int(cl["n_starts"]),
            lambda1_gate=float(cl["lambda1_gate"]),
            lambda1_floor=float(cl["lambda1_floor"]),
            transient_steps=int(round(float(cl["transient_check_tu"]) / float(data["dt"]))),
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

    def equilibria(self, rho):
        """C+, C- and the origin of the target at rho, in this order (:meth:`rcbif.systems.Lorenz.equilibria`); at and below the
        pitchfork (rho <= 1), where C+- are born, they are taken at the origin."""
        eq = self.system(rho).equilibria()
        if "C+" not in eq:
            eq["C+"] = eq["C-"] = eq["origin"]
        return {"C+": eq["C+"], "C-": eq["C-"], "origin": eq["origin"]}

    def equilibrium_xs(self, rho):
        """The x coordinates of C+, C- and the origin: what a loop observing x alone can be seeded with."""
        return [float(e[0]) for e in self.equilibria(rho).values()]

    def trajectory(self, rho, ic, n, transient=0.0):
        """n samples dt apart of the orbit from ic after discarding ``transient`` time units."""
        return integrate(
            self.system(rho), np.asarray(ic, float), int(n), self.dt, transient=float(transient), substeps=self.substeps
        )

    def attractor_record(self, rho, n):
        return self.trajectory(rho, self.attractor_start, n, transient=self.attractor_transient_tu)

    def attractor_regime(self, rho):
        """True when the orbit from the attractor start (after the transient) has not settled on C+-: the record is the
        attractor."""
        if rho < self.end_of_chaos:
            return False
        return self.on_attractor(self.attractor_record(rho, 2 * SETTLED_ROWS)[:, 0])

    def on_attractor(self, x):
        """Whether an x series of the target is still moving at its end: on an attractor, not settling on C+-."""
        return bool(np.ptp(np.asarray(x, float)[-SETTLED_ROWS:]) >= SETTLED_SWING)

    def true_lyapunov(self, rho, u0, total_tu):
        """The target's Lyapunov exponents per time unit from u0 over ``total_tu`` time units (the repository's one routine:
        Benettin QR along the time-dt map, central-difference Jacobian, the first 200 steps left out)."""
        ref = ReferenceMap(system=self.system(rho), dt=self.dt, substeps=self.substeps, reach=LYAPUNOV_REACH)
        le = analysis.lyapunov_spectrum(ref, np.asarray(u0, float), count=3, steps=int(round(total_tu / self.dt)))
        return [float(v) for v in le["per_time"]]

    def thresholds(self):
        """The classifier's constants, the gates scaled with ``lambda1_gate``."""
        return Thresholds.from_config(self.classifier)

    def which_equilibrium(self, x, rho):
        """The equilibrium a physical x sits at: 'C+', 'C-', 'origin' or 'other' (x alone: C+- by x = +-sqrt(beta (rho - 1))),
        within ``equilibrium_fraction`` (classifier.json) of the size of C+-."""
        eq = self.equilibria(rho)
        x = float(np.atleast_1d(x)[0])
        scale = max(1.0, abs(eq["C+"][0]), abs(eq["C+"][2]))
        for name, e in eq.items():
            if abs(x - e[0]) < float(self.classifier["thresholds"]["equilibrium_fraction"]) * scale:
                return name
        return "other"

    def measure_lambda1_gate(self, rho, total_tu=1000.0):
        """Recompute the gate: the target's lambda_1 at rho from the end of the attractor record (transient, warm-up + training +
        check rows) over ``total_tu`` time units, by the repository's routine."""
        r = self.records
        rec = self.attractor_record(rho, r["warm_attractor"] + r["rows"] + r["check"])
        return self.true_lyapunov(rho, rec[-1], total_tu=total_tu)[0]
