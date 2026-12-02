"""The Lorenz route, the names of the fixed points, from their readouts: the origin, C+- (named "mirror pair"), on the z axis
("z-axis"), other (:func:`namer`).

* Where the C+- of a target is known at the point, C+- is the fixed point that lies where that C+- is
  (:func:`target_pair_offset`), the nearest one on its side of x = 0: no symmetry is asked of the model's pair -- it can be
  lopsided, and observed through x alone the model's origin need not sit at 0. Along rho, a model's fixed points and the
  target's own are named against the Lorenz system's C+- at that rho; the gain's reference (along eps) against its own C+-,
  that of :class:`rcbif.systems.LorenzEuler`.
* A model along the gain has no target to compare with (the gain is not a variable of the target): its names are by geometry
  -- the symmetry is the Lorenz system's, (x, y, z) -> (-x, -y, z); for a readout of x alone, x -> -x (:func:`mirror_image`).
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


def on_z_axis(readout, fraction: float) -> bool:
    """Whether a fixed point lies on the z axis: it is its own mirror image within ``fraction`` of its size (its largest
    coordinate). A readout of x alone has no z axis to lie on off the origin."""
    r = np.asarray(readout, float).ravel()
    scale = max(float(np.max(np.abs(r))), 1e-12)
    return bool(float(np.max(np.abs(r - mirror_image(r)))) / 2.0 < fraction * scale)


def fixed_point_class(readout, others: list, mirror_fraction: float) -> str:
    """Name a fixed point that is not the origin by geometry (a model along the gain): on the z axis (:func:`on_z_axis`), of a
    mirror pair (its mirror image is another fixed point of ``others``: C+-), or other; within ``mirror_fraction`` of its size
    (its largest coordinate). The z axis is tested before the mirror pair."""
    r = np.asarray(readout, float).ravel()
    if on_z_axis(r, mirror_fraction):
        return "z-axis"
    scale = max(float(np.max(np.abs(r))), 1e-12)
    image = mirror_image(r)
    for other in others:
        if float(np.max(np.abs(np.asarray(other, float).ravel() - image))) < mirror_fraction * scale:
            return "mirror pair"
    return "other"


def target_pair_offset(readout, target_plus, fraction):
    """How far a fixed point lies from the target's own C+ or C- -- the one on its side of x = 0 --: the largest over the
    coordinates of |its coordinate - the target's| / max(1, |the target's|), when that is within ``fraction`` (every coordinate
    within ``fraction`` of the target's, or of 1 where the target's is below 1); None when it is not, or where the target has no
    pair (``target_plus`` None: rho <= 1). ``target_plus`` is the target's C+ (its first coordinates are compared with a shorter
    readout)."""
    if target_plus is None:
        return None
    r = np.asarray(readout, float).ravel()
    c = np.asarray(target_plus, float).ravel()[: r.size]
    c = c if r[0] >= 0 else mirror_image(c)
    offset = float(np.max(np.abs(r - c) / np.maximum(1.0, np.abs(c))))
    return offset if offset <= fraction else None


def namer(reach, th: Thresholds, pair_offset=None):
    """The names of the fixed points of a point of the sweep. The origin first: the one fixed point nearest 0 (by its largest
    coordinate; none where two are equally near), when it lies within ``th.origin_fraction`` x reach of it -- a point of the
    sweep has at most one origin. Then:

    * where the C+- of a target is known (``pair_offset``: a readout -> its offset from that C+-, None out of its range:
      :func:`target_pair_offset`; along rho the Lorenz system's at the point's rho, for the gain's reference its own), C+-
      ("mirror pair") is the fixed point in the range of that C+- on its side of x = 0, the nearest to it when there are
      several there (the rest are 'other'); a fixed point out of that range is on the z axis (:func:`on_z_axis`) or other. No
      symmetry is asked of the pair.
    * where none is (``pair_offset`` None: a model along the gain), by geometry (:func:`fixed_point_class`).

    The pair born at the pitchfork stays within the origin's tolerance for a while after it and is named by the rest of the
    rules."""

    def size_of(readout):
        return float(np.max(np.abs(np.asarray(readout, float))))

    def is_origin(readout, others):
        size = size_of(readout)
        return size < th.origin_fraction * reach and all(size < size_of(o) for o in others)

    def rank(readout):
        """The order of the candidates for C+- on one side: the nearer to the target's first (ties by the readout)."""
        return (pair_offset(readout), tuple(np.asarray(readout, float).ravel()))

    def name(readout, others):
        r = np.asarray(readout, float).ravel()
        if is_origin(r, others):
            return "origin"
        if pair_offset is None:  # a model along the gain: no target's C+- to compare with
            return fixed_point_class(r, others, th.mirror_fraction)
        if pair_offset(r) is None:  # out of the range of the target's C+-
            return "z-axis" if on_z_axis(r, th.mirror_fraction) else "other"
        rivals = [
            o
            for o in others
            if np.sign(np.asarray(o, float).ravel()[0]) == np.sign(r[0])
            and not is_origin(o, [q for q in others if q is not o] + [r])
            and pair_offset(o) is not None
        ]
        return "mirror pair" if all(rank(r) < rank(o) for o in rivals) else "other"

    return name
