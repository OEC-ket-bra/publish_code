"""Fig. 2, the conventions: what a run reads from its configs (:class:`Setup`) -- the target dx/dt = -y - z, dy/dt = x + a y,
dz/dt = b + z (x - c) with b of data.json and its sampling, the record of a point and the readout (rc.json), the measurement
of a point (classifier.json).
"""

from __future__ import annotations

from dataclasses import dataclass

from rcbif.classify import Thresholds, Windows
from rcbif.systems import Rossler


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
