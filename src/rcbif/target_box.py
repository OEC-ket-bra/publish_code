"""The box a model of the target is held to: an orbit of the model has left the target (diverged) when a sample of it lies outside
this box (:func:`rcbif.multistart.left_target`).

* The box of a sweep is the target's own extent over the parameter values the sweep explores. The target's run of the same
  experiment writes, at every point, the smallest and largest value of each observed coordinate over the orbits of all its
  attractors -- the orbits after their transient (:func:`extent`, :func:`extent_columns`); a point where the target has no
  attractor adds nothing. The box (:func:`box_of_table`) takes, over the points within the sweep's range, the smallest of these
  smallest and the largest of these largest values, and widens each side at both ends by ``margin`` times its length.
* A sweep with no target run along it -- the gain, whose variable the target does not have -- takes the box of the sweep whose
  target it shares (Fig. 1's line).
"""

from __future__ import annotations

import numpy as np

from rcbif.io import read_csv

AXES = ("x", "y", "z")  # the names of the observed coordinates, in the readout's order


def extent(orbits):
    """(smallest, largest) value of each coordinate over ``orbits`` (arrays of samples x coordinates): each orbit's first, then
    theirs over the orbits; None when there is no orbit."""
    orbits = [np.asarray(u, float) for u in orbits if u is not None and np.size(u)]
    if not orbits:
        return None
    return np.min([u.min(axis=0) for u in orbits], axis=0), np.max([u.max(axis=0) for u in orbits], axis=0)


def extent_columns(ext):
    """A point's extent as the columns of its row: <axis>_min and <axis>_max for each observed coordinate (none without one)."""
    if ext is None:
        return {}
    lo, hi = ext
    cols = {}
    for name, a, b in zip(AXES, lo, hi):
        cols[f"{name}_min"] = float(a)
        cols[f"{name}_max"] = float(b)
    return cols


class Box:
    """The box ``lo`` .. ``hi`` (one value per observed coordinate), each side widened at both ends by ``margin`` times its
    length. A sample has left it when it is not finite or lies outside it in any coordinate."""

    def __init__(self, lo, hi, margin: float):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        widen = margin * (hi - lo)
        self.lo, self.hi = lo - widen, hi + widen

    def outside(self, observations) -> np.ndarray:
        x = np.asarray(observations, float)
        return ~np.all(np.isfinite(x), axis=1) | np.any((x < self.lo) | (x > self.hi), axis=1)

    def as_dict(self):
        """The box for a run's config snapshot."""
        return {"lo": [float(v) for v in self.lo], "hi": [float(v) for v in self.hi]}


def box_of_table(path, inside, n_axes: int, margin: float) -> Box:
    """The box of a sweep from the target's table at ``path`` (its run's points.csv or plane.csv, with the extent columns): over
    the rows for which ``inside(row)`` holds (the points within the sweep's range) and that have an extent, the smallest of the
    smallest and the largest of the largest values of the first ``n_axes`` observed coordinates."""
    names = AXES[:n_axes]
    rows = [r for r in read_csv(path) if inside(r) and r.get(f"{names[0]}_min") is not None]
    if not rows:
        raise ValueError(f"no point of {path} within the sweep's range has an extent")
    lo = [min(float(r[f"{a}_min"]) for r in rows) for a in names]
    hi = [max(float(r[f"{a}_max"]) for r in rows) for a in names]
    return Box(lo, hi, margin)
