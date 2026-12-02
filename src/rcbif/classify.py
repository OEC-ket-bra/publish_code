"""Reading an orbit: the Poincare section at the maxima of one coordinate, its period, and the state label; and the settings of
classifier.json it is read with (:class:`Windows`, how long an orbit is run; :class:`Thresholds`, the constants of the label).

One classifier serves every sweep in this repository -- the predictor's and
the reference map's, Lorenz and Rossler -- so that two diagrams are always the same
measurement of two systems.

The section
    The local maxima of one coordinate (classifier.json's ``section``: ``z`` in Fig. 1, ``x`` in Figs. 2 and 3)
    are located from the sampled orbit and refined with a cubic spline
    through the series; the spline's state at the refined maximum (the
    maximum itself and every other observed coordinate interpolated there) is
    the section point. At a maximum the flow is tangent to the surface
    ``dw/dt = 0``, so this is a genuine Poincare section; the points keep
    every observed coordinate (all three, or x alone for a loop that reads out
    x alone) because that surface can be degenerate in a projection (at an
    ``x`` maximum of Rossler ``z = -y``, so the (y, z) points lie on a line
    and the splittings visible in ``x`` would be lost).

The period
    A period-k orbit gives k tight groups of section points, visited in a fixed
    cyclic order. The tail is settled by the time its section is read (the
    sweep follows an orbit until it is), so every section point counts.
    Single-linkage clustering yields all candidate groupings; a grouping is
    accepted only if (i) the smallest gap between groups is at least
    ``separation`` times the largest group diameter, (ii) every group is
    visited at least ``min_revisit`` times, and (iii) the i-th and the
    (i+k)-th section point fall in the same group for every i. The finest
    accepted grouping is the period; if none is accepted the orbit is not
    periodic at this resolution (a chaotic orbit's section fills a curve and
    fails (i) at every cut). Fewer than ``min_section`` points read nothing.

The label
    ``chaotic``, ``period-k`` (periods are counted up to ``max_period`` = 8),
    ``torus`` (no period, two neutral exponents, and section points that form
    one closed curve), or ``unresolved`` (everything else: still shrinking or
    growing, a period above 8 or beyond this window's reach, too few section
    points). The other labels
    of the sweep -- ``fixed point`` (a point, or
    an orbit settling onto a stable fixed point that Newton finds from its
    end) and ``diverged`` (left the target: outside the bounds of the point, or the
    reservoir pinned at tanh's rails) -- are decided in :mod:`rcbif.multistart` before
    classification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.interpolate import CubicSpline
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist, pdist, squareform

COINCIDE = 2e-3  # section points within this fraction of the amplitude coincide (period 1; the settledness floor)
MIN_SAMPLES = 4  # a series of fewer samples than this has no section (four samples determine a cubic)
EDGE = 4  # maxima closer than this to either end of the tail are dropped (the spline is less accurate there)
# maxima fewer samples apart than this (the median spacing) come too fast for the spline to refine: the samples are used
MIN_SPACING = 4
MIN_HALVES = 4  # section points needed before the spreads of the section's two halves are compared (two per half)
NIL_SWING = 1e-14  # a first half whose widest swing is below this has none: the ratio of the halves is taken as 1


@dataclass(frozen=True)
class Windows:
    """How long an orbit is run to be read, in map steps (classifier.json's ``windows``). The transient and the exponents'
    window are matched between the systems in Lyapunov times (at each figure's reference point: about 27 and 72); the rollout
    is not (Lorenz's is twice Rossler's), so the tail read for the label is 81 Lyapunov times for Lorenz and 27 for Rossler."""

    rollout_steps: int  # one rollout of the starts
    rollout_transient: int  # its first steps, left out: the tail after them is what is read
    le_steps: int  # the orbit the Lyapunov exponents are measured along
    max_extensions: int = 3  # further rollout windows an orbit is followed for while its tail cannot be read

    @staticmethod
    def from_config(cfg: dict) -> "Windows":
        return Windows(**{k: int(v) for k, v in cfg.items()})


@dataclass(frozen=True)
class Thresholds:
    """The constants the classifier uses; the three exponent gates scale with the target's lambda_1."""

    chaos_high: float  # lambda_1 above this (per time unit): chaotic, no section test needed
    chaos_low: float  # lambda_1 above this after the section test found no period: chaotic
    neutral: float  # |lambda_i| (per time unit) below this counts as a zero exponent; two zeros, no period and a curve-filling section: a torus
    point_fraction: float = 1e-3  # tail amplitude below this fraction of the reach: a fixed point
    # section points within this fraction of the amplitude coincide: period 1, and nothing left to settle
    coincide: float = COINCIDE
    settling_fraction: float = 0.02  # amplitude below this (or any amplitude if still shrinking): Newton from the end decides whether it is settling onto a stable fixed point
    saturation: float = 0.5  # fraction of units at the rails above this: the orbit has left the target (diverged); the fixed point is not used
    # the target itself: farther than this multiple of the reach from the data's centre, it has left (target_box.DataBounds)
    runaway: float = 10.0
    # a model of the target: outside the target's own extent over the parameter values of its sweep, each side widened at both ends
    # by this fraction of its length (1.2 times as long), it has left (target_box.Box)
    box_margin: float = 0.1
    separation: float = 6.0  # group gap / group diameter needed for a period
    min_revisit: float = 3.0  # visits of every group needed for a period
    max_period: int = 8  # periods are counted up to this; a longer one is not resolved ('unresolved')
    min_section: int = 5  # fewer section points than this read no period at all
    min_crossings: int = 24  # section points needed to call an orbit a torus (every period up to 8 had min_revisit visits and none was found)
    settled_decay: float = 0.9  # second-half / first-half amplitude (or section spread) outside [this, 2 - this]: a transient; below this: Newton is tried
    curve_ratio: float = 10.0  # largest / median edge of the section's minimum spanning tree below this: evenly spaced along a curve, not clusters
    # the two ends of that tree within this many median edges of each other: the curve is closed
    closed_ratio: float = 3.0
    # two tails nearer than this fraction of the larger amplitude (chamfer distance): one attractor
    same_orbit: float = 0.05
    # two point-like tails whose ends are nearer than this fraction of the reach: one fixed point
    same_fixed_point: float = 0.05
    # the fixed point nearest 0, when within this fraction of the reach of it: the origin (the Lorenz route's names)
    origin_fraction: float = 0.02
    # (-x, -y, z) within this fraction of the point's size: on the z axis, or (along a sweep not in rho) a mirror pair
    mirror_fraction: float = 0.05
    # along rho, C+- is a fixed point every coordinate of which lies within this fraction of the same coordinate of the target's
    # own C+- at the same rho, the nearest there on its side (the Lorenz route's names)
    target_pair_fraction: float = 0.5
    # a fixed point within this fraction of the reach from an equilibrium of the target stands for it (Fig. 2's names)
    equilibrium_fraction: float = 0.05

    @staticmethod
    def from_config(classifier: dict) -> "Thresholds":
        """The thresholds of a classifier.json: ``thresholds`` with the three exponent gates given as fractions of ``lambda1_gate``
        (the target's lambda_1 at its reference point)."""
        gate = float(classifier["lambda1_gate"])
        t = dict(classifier["thresholds"])
        return Thresholds(
            chaos_high=t.pop("chaos_high") * gate,
            chaos_low=t.pop("chaos_low") * gate,
            neutral=t.pop("neutral") * gate,
            **t,
        )


def widest_swing(samples) -> float:
    """The widest coordinate swing of ``samples`` (samples x coordinates): the largest, over the coordinates, of the largest
    value less the smallest. A tail's amplitude, the spread of a section and the reach of a series are each this."""
    return float(np.max(np.ptp(samples, axis=0)))


def reach_of(series) -> float:
    """The reach of a series (a model's training rows, a record of the target): its widest coordinate swing, the scale of the
    attractor. The fractions of :class:`Thresholds` are fractions of it, and the target's bounds
    (:class:`rcbif.target_box.DataBounds`) a multiple."""
    return widest_swing(series)


def section(series: np.ndarray, channel: int) -> tuple[np.ndarray, np.ndarray]:
    """Refined maxima of ``series[:, channel]`` and the section points (the full state at each maximum).

    A local maximum of the samples is refined by a cubic spline through the
    series: the maximum is the zero of the spline's derivative nearest to the
    sample maximum (within one step), and the section point is the spline of
    every coordinate evaluated there. (A parabola through three samples was
    only accurate to about 1e-3 of the amplitude for a fast cycle of 30 steps
    per turn, which blurred the period-1 test.) Returns ``(values, points)``
    with ``values`` of shape (m,) and ``points`` of shape (m, d);
    ``points[:, channel]`` is ``values``.
    """
    v = np.asarray(series, float)
    n, d_ = v.shape
    if n < MIN_SAMPLES:
        return np.empty(0), np.empty((0, d_))
    w = v[:, channel]
    hit = np.flatnonzero((w[1:-1] > w[:-2]) & (w[1:-1] >= w[2:])) + 1  # sample-level maxima
    hit = hit[(hit >= EDGE) & (hit <= n - 1 - EDGE)]  # the spline's ends are less accurate
    if hit.size == 0:
        return np.empty(0), np.empty((0, d_))
    if hit.size > 1 and np.median(np.diff(hit)) < MIN_SPACING:
        return w[hit], v[hit]  # a maximum every few samples: too fast to refine, the samples are used
    t = np.arange(n, dtype=float)
    splines = [CubicSpline(t, v[:, k]) for k in range(d_)]
    roots = splines[channel].derivative().roots(extrapolate=False)
    roots = roots[np.isfinite(roots)]
    roots = np.sort(roots[splines[channel](roots, 2) < 0])  # maxima only
    where = hit.astype(float)
    if roots.size:  # each sample maximum moves to the nearest maximum of the spline, if that lies within one step
        if roots.size == 1:  # the one there is
            nearest = np.full_like(where, roots[0])
        else:  # the nearer of the two on either side of the sample maximum (roots j - 1 and j)
            j = np.clip(np.searchsorted(roots, where), 1, roots.size - 1)
            nearest = np.where(np.abs(roots[j] - where) < np.abs(roots[j - 1] - where), roots[j], roots[j - 1])
        where = np.where(np.abs(nearest - where) <= 1.0, nearest, where)
    points = np.column_stack([s(where) for s in splines])
    return points[:, channel], points


def period_of_section(points: np.ndarray, amplitude: float, th: Thresholds) -> int:
    """The period read off the section points of a settled tail (0 when no grouping is convincing).

    Fewer than ``min_section`` points read nothing; all points within
    ``coincide`` of the amplitude (the widest coordinate swing, the same
    measure the settledness floor uses) is period 1. Every group must be
    visited at least ``min_revisit`` times, so a run of identical labels (one
    big group plus stray points) cannot pass the cyclic-order test.
    """
    pts = np.asarray(points, float)
    n = pts.shape[0]
    if n < th.min_section:
        return 0
    if section_spread(pts) <= th.coincide * max(abs(amplitude), 1e-300):
        return 1  # all section points coincide: period 1
    Z = linkage(pts, method="single")
    heights = Z[:, 2]  # merge heights, ascending; n - 1 of them
    k_max = int(min(th.max_period, n // th.min_revisit))
    for k in range(k_max, 1, -1):  # finest grouping first
        labels = fcluster(Z, t=k, criterion="maxclust")
        if int(labels.max()) != k or int(np.bincount(labels)[1:].min()) < th.min_revisit:
            continue
        # single linkage: with k clusters left, the next merge height is the smallest gap between groups
        gap = float(heights[n - k])
        diam = 0.0
        for c in range(1, k + 1):
            member = pts[labels == c]
            if member.shape[0] > 1:
                diam = max(diam, float(pdist(member).max()))
        if gap < th.separation * max(diam, 1e-300):
            continue
        if not np.array_equal(labels[:-k], labels[k:]):  # the i-th and the (i+k)-th point share a group
            continue
        return k
    return 0


def orbit_stats(tail: np.ndarray, channel: int, coincide: float = COINCIDE) -> tuple[dict, np.ndarray]:
    """Amplitude, decay ratios and section of a tail: the numbers every label rests on.

    ``amplitude`` is the widest coordinate swing, ``decay`` the second half's
    amplitude over the first half's and ``section_decay`` the same ratio for
    the spread of the section points (both 1 for a settled orbit; the second
    sees a small modulation on a large cycle, next to a period-doubling point,
    that the first cannot). Returns the record (with the section's size) and
    the section points.
    """
    tail = np.asarray(tail, float)
    amplitude = widest_swing(tail)
    decay = _half_ratio(tail)
    values, points = section(tail, channel)
    # a section whose whole spread is within the period-1 tolerance (``coincide`` of the amplitude, the
    # same test period_of_section applies) has nothing left to settle
    if points.shape[0] >= MIN_HALVES and section_spread(points) > coincide * amplitude:
        section_decay = _half_ratio(points)
    else:
        section_decay = 1.0
    rec = {
        "amplitude": amplitude,
        "decay": decay,
        "section_decay": section_decay,
        "n_section": int(values.size),
        "period": 0,
    }
    return rec, points


def section_spread(points: np.ndarray) -> float:
    """The widest coordinate swing of a set of section points (the measure the period-1 test and the settledness floor share)."""
    return widest_swing(points) if points.shape[0] else 0.0


def _half_ratio(samples: np.ndarray) -> float:
    """Widest coordinate swing of the second half of ``samples`` over the first half's (1 if the first is nil)."""
    half = samples.shape[0] // 2
    first = widest_swing(samples[:half])
    return widest_swing(samples[half:]) / first if first > NIL_SWING else 1.0


def is_settled(stats: dict, th: Thresholds) -> bool:
    """Have the tail's amplitude and its section spread stopped changing (second half over first half within
    ``settled_decay``)?

    A tail that fails this is a transient -- a limit cycle just born, a spiral
    leaving an unstable focus, a slow escape, a shrinking orbit that Newton
    could not pin to a stable fixed point, a period-doubling split still
    growing or fading -- and the sweep follows the orbit for another window
    before reading it; the classifier labels such a tail ``unresolved`` only
    after the last extension.
    """
    tol = 1.0 - th.settled_decay
    return abs(float(stats["decay"]) - 1.0) <= tol and abs(float(stats.get("section_decay", 1.0)) - 1.0) <= tol


def section_is_closed_curve(points: np.ndarray, th: Thresholds) -> bool:
    """Do the section points lie along one closed curve (the invariant circle of a torus)?

    The minimum spanning tree of points sampled along a smooth closed curve is
    a single path -- no point has more than two neighbours, exactly two ends
    -- with edges all of one size (largest / median a few), and its two ends
    lie within a few spacings of each other because the loop closes. Clusters
    (a periodic orbit) give a few long edges among tiny ones; an arc or a
    line of converging points (a transient, a chaotic band) has its ends far
    apart; a cloud has branches. A periodic orbit right at a period-doubling
    point has two near-zero exponents too, so the exponents alone cannot tell
    it from a torus.
    """
    pts = np.asarray(points, float)
    n = pts.shape[0]
    if n < th.min_crossings:
        return False
    d = squareform(pdist(pts))
    d[d == 0.0] = 1e-300  # zero means 'no edge' to the graph routine
    np.fill_diagonal(d, 0.0)
    tree = minimum_spanning_tree(d).tocoo()
    if tree.nnz != n - 1:
        return False
    edges = tree.data
    median = max(float(np.median(edges)), 1e-300)
    if edges.max() >= th.curve_ratio * median:
        return False
    degree = np.bincount(np.concatenate([tree.row, tree.col]), minlength=n)
    ends = np.flatnonzero(degree == 1)
    if degree.max() > 2 or ends.size != 2:
        return False
    return bool(d[ends[0], ends[1]] <= th.closed_ratio * median)


def classify_orbit(tail: np.ndarray, exponents, th: Thresholds, channel: int) -> dict:
    """Label one settled, bounded orbit that is not a fixed point (the tail of a rollout after its transient).

    ``exponents`` are the orbit's leading Lyapunov exponents per time unit
    (three values, NaN when not measured). Precondition: ``tail`` is a
    non-empty, finite (steps x observed coordinates: 3, or 1 for a loop that
    reads out x alone) array. Orbits that left the target (diverged:
    not finite, outside the bounds of the point, or the reservoir pinned at the
    rails of tanh) and orbits that are, or are settling onto, a fixed point are
    decided by :func:`rcbif.multistart.measure_point` before any orbit reaches
    this function, and a tail that has not settled (:func:`is_settled`) is
    followed for further windows first; it reaches this function only after
    the last extension.
    """
    rec, points = orbit_stats(tail, channel, th.coincide)
    amplitude = rec["amplitude"]
    lam = np.asarray(exponents, float)
    lambda1 = float(lam[0]) if lam.size else float("nan")
    if np.isfinite(lambda1) and lambda1 > th.chaos_high:
        rec["label"] = "chaotic"
        return rec
    if not is_settled(rec, th):
        # still growing or shrinking (the orbit, or the spread of its section): a transient, not an
        # attractor -- the section would misread it. The sweep only gets here with such a tail after
        # its last extension
        rec["label"] = "unresolved"
        return rec
    period = period_of_section(points, amplitude, th)
    rec["period"] = period
    n_neutral = int(np.sum(np.abs(lam[np.isfinite(lam)]) < th.neutral))
    if period:
        rec["label"] = f"period-{period}"
    elif np.isfinite(lambda1) and lambda1 > th.chaos_low:  # weak chaos
        rec["label"] = "chaotic"
    elif n_neutral >= 2 and section_is_closed_curve(points, th):
        # two neutral directions (the flow's and a second incommensurate frequency) and a section
        # that is one closed curve: a torus
        rec["label"] = "torus"
    else:
        # settled, not chaotic, no period up to 8, not a torus: a period above 8 or beyond this
        # window's reach, or a section too small to read
        rec["label"] = "unresolved"
    return rec


def chamfer_distance(a: np.ndarray, b: np.ndarray, n_sub: int = 1000) -> float:
    """Symmetric median nearest-neighbour distance between two orbit tails (subsampled)."""
    a = a[np.linspace(0, a.shape[0] - 1, min(n_sub, a.shape[0])).astype(int)]
    b = b[np.linspace(0, b.shape[0] - 1, min(n_sub, b.shape[0])).astype(int)]
    d = cdist(a, b)
    return float(max(np.median(d.min(axis=1)), np.median(d.min(axis=0))))


def dedupe_orbits(tails: list[np.ndarray], reach: float, th: Thresholds) -> list[int]:
    """Group orbit tails that lie on the same attractor (``th``: ``point_fraction``, ``same_fixed_point``, ``same_orbit``);
    returns a group index per tail."""
    # one representative per group (its tail, its amplitude): the group's first tail
    reps: list[tuple[np.ndarray, float]] = []
    groups = []
    for t in tails:
        amp = widest_swing(t) if t.shape[0] > 1 else 0.0
        hit = None
        for k, (r, ramp) in enumerate(reps):  # compared with each group's representative in turn
            tiny = th.point_fraction * reach  # an amplitude below this is a point
            if amp < tiny and ramp < tiny:
                if np.linalg.norm(t[-1] - r[-1]) < th.same_fixed_point * reach:  # the same fixed point
                    hit = k
                    break
            elif chamfer_distance(t, r) < th.same_orbit * max(amp, ramp, tiny):  # the same orbit
                hit = k
                break
        if hit is None:
            reps.append((t, amp))
            hit = len(reps) - 1
        groups.append(hit)
    return groups


def complexity(label: str) -> float:
    """Ranking of attractor classes (higher = more complex), used to order coexisting attractors.

    chaotic > torus > period-k > fixed point > unresolved > diverged: a bounded orbit that has not
    settled yet still outranks the escape from the target.
    """
    if label == "chaotic":
        return 6.0
    if label == "torus":
        return 5.0
    if label.startswith("period-"):
        return 4.0 + min(int(label.split("-")[1]), 64) / 100.0
    if label == "fixed point":
        return 2.0
    if label == "unresolved":
        return 1.5
    if label == "diverged":
        return 0.0
    raise ValueError(f"unknown label {label!r}")
