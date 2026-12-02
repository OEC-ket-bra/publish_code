"""Fig. 1, the conventions: what a run reads from its configs (:class:`Setup`) -- the target and its sampling (data.json), the
records the models are trained on and the readout (rc.json), the measurement of a point and the events (classifier.json).
"""

from __future__ import annotations

from dataclasses import dataclass

from rcbif.classify import Thresholds, Windows
from rcbif.systems import Lorenz

# the coordinates of (x, y, z) a model is given and reads out: all three
N_OBSERVED = 3


@dataclass(frozen=True)
class Setup:
    """The conventions of a Fig. 1 run, read from its configs: the target and its sampling (data.json), the records the models
    are trained on and the readout (rc.json), and the measurement of a point and the events (classifier.json)."""

    sigma: float
    beta: float
    dt: float
    substeps: int
    starts: tuple
    warm: int
    rows: int
    ridge: float
    rcond: float | None
    windows: Windows
    th: Thresholds
    channel: int  # the coordinate whose maxima make the section
    n_starts: int  # the rollout starts of a point: evenly spaced rows of the training states (of the target's records)
    transient_steps: int  # the long-transient test of every chaotic attractor, in map steps (0: off)
    separatrix: dict  # delta and horizon of the separatrix method
    # the origin's pitchfork: a stable fixed point on each side of it, nearer than this times the state scale (in state space)
    pitchfork_radius: float

    @staticmethod
    def from_config(cfg: dict) -> "Setup":
        data, rc, cl = cfg["data"], cfg["rc"], cfg["classifier"]
        return Setup(
            sigma=float(data["sigma"]),
            beta=float(data["beta"]),
            dt=float(data["dt"]),
            substeps=int(data["substeps"]),
            starts=tuple(tuple(float(v) for v in s) for s in rc["records"]["starts"]),
            warm=int(rc["records"]["warm"]),
            rows=int(rc["records"]["rows"]),
            ridge=float(rc["readout"]["ridge"]),
            rcond=rc["readout"]["rcond"],
            windows=Windows.from_config(cl["windows"]),
            th=Thresholds.from_config(cl),
            channel="xyz".index(cl["section"]),
            n_starts=int(cl["n_starts"]),
            transient_steps=int(round(float(cl["transient_check_tu"]) / float(data["dt"]))),
            separatrix=cl["separatrix"],
            pitchfork_radius=float(cl["events"]["pitchfork_radius"]),
        )

    def system(self, rho):
        return Lorenz(sigma=self.sigma, rho=float(rho), beta=self.beta)
