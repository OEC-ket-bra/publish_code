"""Fig. 3, the return map of an x series: its coordinate, the maxima of |x| (:func:`xmax_series`), and the distance of a map from
the target's (:func:`tent_distance`).
"""

from __future__ import annotations

import numpy as np


def xmax_series(x):
    """Maxima of |x| (the return-map coordinate of the x-only problem; the target's map is a one-valued tent)."""
    z = np.abs(np.asarray(x, float).ravel())
    i = np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:])) + 1
    return z[i]


def tent_distance(zl, zt, nbins=32):
    """Distance between two return maps (binned medians of z_{n+1} over the target's z_n range): mean |difference| / range,
    and the fraction of the target's bins the loop covers."""
    if zl.size < 10 or zt.size < 10:
        return float("nan"), 0.0
    lo, hi = float(zt.min()), float(zt.max())
    edges = np.linspace(lo, hi, nbins + 1)
    d, cov, n = [], 0, 0
    for i in range(nbins):
        mt = (zt[:-1] >= edges[i]) & (zt[:-1] < edges[i + 1])
        ml = (zl[:-1] >= edges[i]) & (zl[:-1] < edges[i + 1])
        if mt.sum() >= 3:
            n += 1
            if ml.sum() >= 3:
                cov += 1
                d.append(abs(np.median(zl[1:][ml]) - np.median(zt[1:][mt])))
    return (float(np.mean(d) / (hi - lo)) if d else float("nan")), (cov / n if n else 0.0)
