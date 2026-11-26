"""The Lorenz route, the names of the fixed points, from their readouts: the origin, on the z axis, a mirror pair (C+-), other
(:func:`namer`). The names are geometric -- the symmetry is the Lorenz system's, (x, y, z) -> (-x, -y, z); for a readout of x
alone, x -> -x (:func:`mirror_image`) -- and, along a sweep in rho, a mirror pair keeps its name only where the target's own
C+- is (:func:`within_target_pair`): a model can have other mirror pairs, far from the target's.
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


def within_target_pair(readout, target_plus, fraction) -> bool:
    """Whether a fixed point lies in the range of the target's own mirror pair: every coordinate within ``fraction`` of the same
    coordinate of the target's C+ or C- -- the one on its side of x = 0 -- (within ``fraction`` itself where that coordinate is
    below 1). ``target_plus`` is the target's C+ (its first coordinates are compared with a shorter readout); None where the
    target has no pair (rho <= 1): nothing is in its range there."""
    if target_plus is None:
        return False
    r = np.asarray(readout, float).ravel()
    c = np.asarray(target_plus, float).ravel()[: r.size]
    c = c if r[0] >= 0 else mirror_image(c)
    return bool(np.all(np.abs(r - c) <= fraction * np.maximum(1.0, np.abs(c))))


def namer(reach, th: Thresholds, in_target_range=None):
    """The names of the fixed points of a point of the sweep: those of :func:`fixed_point_class` (on the z axis, a mirror pair, other),
    and the origin -- only the fixed point nearest the origin (and any within ``th.same_origin`` x reach of it: the same point found
    twice), when it lies within ``th.origin_fraction`` x reach of it. The pair born at the pitchfork stays within that tolerance for a
    while after it and is named by the rest of the rules -- a mirror pair, or 'other' when the model breaks the symmetry.
    ``in_target_range`` (a readout -> bool, :func:`within_target_pair` at the point's rho; None along a sweep that is not in rho)
    says whether a fixed point is where the target's own C+- is: a mirror pair elsewhere is 'other'."""

    def name(readout, others):
        r = np.asarray(readout, float).ravel()
        pts = [r] + [np.asarray(o, float).ravel() for o in others]
        nearest = min(pts, key=lambda q: float(np.max(np.abs(q))))
        if (
            float(np.max(np.abs(r))) < th.origin_fraction * reach
            and float(np.max(np.abs(r - nearest))) < th.same_origin * reach
        ):
            return "origin"
        cls = fixed_point_class(r, others, th.mirror_fraction)
        if cls == "mirror pair" and in_target_range is not None and not in_target_range(r):
            return "other"  # a mirror pair of the model, not the target's
        return cls

    return name
