"""The Lorenz route, the names of the fixed points: by geometry alone, from their readouts -- the origin, on the z axis, a mirror
pair (C+-), other (:func:`namer`). Nothing of the target is used. The symmetry is the Lorenz system's, (x, y, z) -> (-x, -y, z);
for a readout of x alone, x -> -x (:func:`mirror_image`).
"""

from __future__ import annotations

import numpy as np

from rcbif.classify import Thresholds


def mirror_image(readout) -> np.ndarray:
    """The image of a readout under the symmetry: (-x, -y, z) of (x, y, z), -x of x alone."""
    r = np.asarray(readout, float).ravel()
    if r.size == 3:
        return np.array([-r[0], -r[1], r[2]])
    elif r.size == 1:
        return -r
    else:
        raise ValueError(f"a readout of {r.size} coordinates: (x, y, z) or x alone")


def fixed_point_class(readout, others: list, mirror_fraction: float) -> str:
    """Name a fixed point that is not the origin by geometry: on the z axis (it is its own mirror image), of a mirror pair (its mirror
    image is another fixed point of ``others``: C+-), or other; within ``mirror_fraction`` of its size (its largest coordinate). The
    z axis is tested before the mirror pair. A readout of x alone has no z axis to lie on off the origin."""
    r = np.asarray(readout, float).ravel()
    scale = max(float(np.max(np.abs(r))), 1e-12)
    image = mirror_image(r)
    if float(np.max(np.abs(r - image))) / 2.0 < mirror_fraction * scale:
        return "z-axis"
    for o in others:
        if float(np.max(np.abs(np.asarray(o, float).ravel() - image))) < mirror_fraction * scale:
            return "mirror pair"
    return "other"


def namer(reach, th: Thresholds):
    """The names of the fixed points of a point of the sweep: those of :func:`fixed_point_class` (on the z axis, a mirror pair, other),
    and the origin -- only the fixed point nearest the origin (and any within ``th.same_origin`` x reach of it: the same point found
    twice), when it lies within ``th.origin_fraction`` x reach of it. The pair born at the pitchfork stays within that tolerance for a
    while after it and is named by the rest of the rules -- a mirror pair, or 'other' when the model breaks the symmetry."""

    def name(readout, others):
        r = np.asarray(readout, float).ravel()
        pts = [r] + [np.asarray(o, float).ravel() for o in others]
        nearest = min(pts, key=lambda q: float(np.max(np.abs(q))))
        if (
            float(np.max(np.abs(r))) < th.origin_fraction * reach
            and float(np.max(np.abs(r - nearest))) < th.same_origin * reach
        ):
            return "origin"
        return fixed_point_class(r, others, th.mirror_fraction)

    return name
