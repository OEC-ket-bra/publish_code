"""Fig. 2, the first-return map of a chaotic point: the section sequence, -y at the local minima of y (:func:`minima_minus_y`: the
plane dy/dt = 0 through both equilibria, crossed in the direction of the section of Barrio et al. 2009, whose plane x = x_P2
the orbit coming back from its excursion in z grazes, which makes that first-return map jump), of the target
(:func:`truth_sections`) and of a closed loop (:func:`loop_sections`), and the extrema of the binned map that stand out of its
thickness -- 1 = spiral, 2 = screw, >= 3 = funnel; a gappy map = banded, a map that is no curve = scattered
(:func:`return_map_extrema`, :func:`kind_of`).
"""

from __future__ import annotations

import numpy as np

from rcbif.reference_map import BLOWUP
from rcbif.rossler_full_observe.setup import Setup
from rcbif.systems import System, flow_map

# the target's orbit is read in chunks of this many steps (:func:`truth_sections`). The section values do not depend on it, but
# the rule that an orbit is not turning is applied to each chunk on its own, and the integration stops at the end of a chunk
CHUNK = 4000


class BatchRossler(System):
    """Rossler with one (a, c) per row of the state stack (b common): a batch of points integrates as one long vector."""

    def __init__(self, a, c, b):
        self.a, self.c, self.b = np.asarray(a, float), np.asarray(c, float), float(b)

    def rhs(self, u):
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        return np.stack([-y - z, x + self.a * y, self.b + z * (x - self.c)], axis=-1)


def minima_minus_y(series, min_steps_per_minimum):
    """-y at the local minima of y (the samples 1 .. n - 2 with y below both neighbours), refined by the parabola through the
    three samples: the section of the first-return maps. A minimum of y lies on the plane dy/dt = x + a y = 0, which holds both
    equilibria, and is crossed there with d^2y/dt^2 = -y - z > 0 -- the condition of the crossing of Barrio's section, dx/dt > 0
    on the plane x = x_P2: this is that plane turned about P2 until it also holds P1, and it needs no offset.

    An orbit with more than one minimum per ``min_steps_per_minimum`` samples is not turning (one turn of the Rossler orbit takes
    about 120 samples): it flickers from sample to sample, or rests on a fixed point and its minima are rounding errors. It has
    no section (an empty sequence). The rule is applied to ``series`` as a whole: for the target, to each chunk of ``CHUNK``
    steps of its orbit on its own (:func:`truth_sections`: a chunk that is not turning gives no minima, and the other chunks
    still give theirs); for a closed loop, to its whole orbit after the discard (:func:`loop_sections`: all of its minima are
    kept, or none)."""
    w = -series[:, 1]
    j = np.flatnonzero((w[1:-1] > w[:-2]) & (w[1:-1] >= w[2:])) + 1
    if j.size * min_steps_per_minimum > series.shape[0]:
        return np.zeros(0)
    return w[j] - 0.125 * (w[j + 1] - w[j - 1]) ** 2 / (w[j - 1] - 2.0 * w[j] + w[j + 1])


def return_map_extrema(s, settings):
    """The extrema of the first-return map s_n -> s_{n+1} of a section sequence, read off its bin medians (``settings``:
    classifier.json's ``return_map``).

    The pairs (s_n, s_{n+1}) are put in ``bins`` equal-width bins of s_n; a bin with ``min_count`` points or more has a median
    of s_{n+1} and a thickness: the spread (5th to 95th percentile) of s_{n+1} about the straight line fitted to the bin's points.
    A map that is one curve is thin; where the section cuts several sheets of the attractor the pairs lie on several curves, the
    medians jump between them from bin to bin, and the thickness is the distance between the sheets.

    The medians of the non-empty bins, in order, are one polyline. Its turning points are cancelled in pairs -- the pair with the
    smallest oscillation relative to its threshold first -- while the oscillation between two neighbouring turning points (or a
    turning point and an end) is below its threshold: the largest of ``eta`` x the range and the thickness of the two bins they
    lie in. What remains are the extrema that stand out of the map's thickness where they lie.

    Returns ``count`` (None for a sequence shorter than ``min_points``, not finite, or with no bin of ``min_count`` points), ``gap`` (the fraction
    of empty bins between the first and the last non-empty one), ``thickness`` (the 90th percentile of the bins' thickness, as a
    fraction of the range), and for the figures ``centres``, ``medians``, ``mask`` (the non-empty bins) and ``extrema`` (the bins
    of the counted extrema).
    """
    s = np.asarray(s, float)
    nbins, min_count, eta = int(settings["bins"]), int(settings["min_count"]), float(settings["eta"])
    nothing = {
        "gap": None,
        "thickness": None,
        "centres": np.zeros(0),
        "medians": np.zeros(0),
        "mask": np.zeros(0, bool),
    }
    if s.size < int(settings["min_points"]) or not np.isfinite(s).all():
        return {"count": None, **nothing, "extrema": []}
    lo, hi = s.min(), s.max()
    span = hi - lo
    if span <= 0:
        return {"count": 0, **nothing, "gap": 0.0, "thickness": 0.0, "extrema": []}
    before, after = s[:-1], s[1:]
    edges = np.linspace(lo, hi, nbins + 1)
    bin_of = np.clip(np.searchsorted(edges, before, side="right") - 1, 0, nbins - 1)
    medians = np.full(nbins, np.nan)
    thickness = np.zeros(nbins)
    for j in np.flatnonzero(np.bincount(bin_of, minlength=nbins) >= min_count):
        x, y = before[bin_of == j], after[bin_of == j]
        medians[j] = np.median(y)
        about = y - np.polyval(np.polyfit(x, y, 1), x) if np.ptp(x) > 0 else y - medians[j]
        thickness[j] = np.percentile(about, 95) - np.percentile(about, 5)
    mask = np.isfinite(medians)
    bins = np.flatnonzero(mask)
    if bins.size == 0:
        return {"count": None, **nothing, "extrema": []}
    values = medians[bins]

    def turning(kept):
        """``kept`` (positions in ``values``) without those that are not turning points of the polyline through them."""
        v = values[kept]
        inner = [kept[i] for i in range(1, len(kept) - 1) if (v[i] - v[i - 1]) * (v[i + 1] - v[i]) < 0]
        return [kept[0]] + inner + [kept[-1]]

    kept = turning(list(range(bins.size)))
    while len(kept) > 2:
        swings = np.abs(np.diff(values[kept]))
        thresholds = np.array(
            [max(eta * span, thickness[bins[i]], thickness[bins[j]]) for i, j in zip(kept[:-1], kept[1:])]
        )
        k = int(np.argmin(swings / thresholds))
        if swings[k] >= thresholds[k]:
            break
        del kept[max(k, 1) : min(k + 2, len(kept) - 1)]  # the two turning points of the oscillation (an end is not one)
        kept = turning(kept)
    return {
        "count": len(kept) - 2,
        "gap": float(1.0 - bins.size / (bins[-1] - bins[0] + 1)),
        "thickness": float(np.percentile(thickness[bins], 90) / span),
        "centres": 0.5 * (edges[:-1] + edges[1:]),
        "medians": medians,
        "mask": mask,
        "extrema": [int(bins[i]) for i in kept[1:-1]],
    }


def kind_of(count, gap, thickness, settings):
    """The kind of a first-return map from :func:`return_map_extrema`: no section (the sequence is empty or too short for a map:
    the long orbit does not turn, :func:`minima_minus_y`), banded (more than ``gap_banded`` of its bins empty), scattered (thicker
    than ``thick_scattered`` of the range: no curve), else by its
    extrema: 0 monotone, 1 spiral, 2 screw, 3 or more funnel."""
    if count is None:
        return "no section"
    elif gap > settings["gap_banded"]:
        return "banded"
    elif thickness > settings["thick_scattered"]:
        return "scattered"
    elif count == 0:
        return "monotone"
    elif count == 1:
        return "spiral"
    elif count == 2:
        return "screw"
    elif count >= 3:
        return "funnel"
    else:
        raise ValueError(f"a negative count of extrema: {count}")


def truth_sections(setup: Setup, a, c, starts):
    """The section sequence (:func:`minima_minus_y`) of the target at a batch of points (a_i, c_i) from ``starts`` (k x 3),
    integrated as one batch until every surviving point has ``minima`` section points (``max_time_units`` at most) after
    ``discard_time_units`` (classifier.json's ``sections``). The orbit is read in chunks of ``CHUNK`` steps, each opened by the
    last state of the one before and preceded by the state before that, so that no minimum is lost or repeated between two
    chunks; the rule that the orbit is not turning is applied to each chunk on its own. The batch stops at the end of the first
    chunk after which every surviving point has enough section points, so a point's sequence is as long as the slowest point of
    its batch needs: its length depends on the batch it is in. Returns the sequences and which points diverged (not finite, or
    beyond ``BLOWUP``)."""
    sections, chunk = setup.sections, CHUNK
    target, t_max, t_discard = (
        int(sections["minima"]),
        float(sections["max_time_units"]),
        float(sections["discard_time_units"]),
    )
    a = np.asarray(a, float)
    c = np.asarray(c, float)
    system = BatchRossler(a, c, setup.b)
    states = np.array(starts, float).reshape(-1, 3)
    k = states.shape[0]
    previous = None  # the state before the one that opens the chunk
    sequences = [[] for _ in range(k)]
    dead = np.zeros(k, bool)

    def advance(st):
        with np.errstate(all="ignore"):
            st = flow_map(system, st, setup.dt, setup.substeps)
        bad = ~np.all(np.isfinite(st), axis=1) | (np.abs(st).max(axis=1) > BLOWUP)
        if bad.any():
            dead[bad] = True
            st[bad] = 0.0
        return st

    for _ in range(int(round(t_discard / setup.dt))):
        states = advance(states)
    t = 0.0
    buf = np.empty((chunk + 1, k, 3))
    while t < t_max:
        buf[0] = states
        for j in range(1, chunk + 1):
            states = advance(states)
            buf[j] = states
        for i in range(k):
            if not dead[i]:  # the minima at the samples 0 .. chunk - 1 (the last sample opens the next chunk)
                window = buf[:, i, :] if previous is None else np.vstack([previous[i][None, :], buf[:, i, :]])
                sequences[i].append(minima_minus_y(window, sections["min_steps_per_minimum"]))
        previous = buf[chunk - 1].copy()
        t += chunk * setup.dt
        if min((sum(len(v) for v in sequences[i]) for i in range(k) if not dead[i]), default=target) >= target:
            break
    return [np.concatenate(v) if v else np.zeros(0) for v in sequences], dead


def loop_sections(loop, start, sections):
    """The section sequence (:func:`minima_minus_y`) of a loop's orbit from ``start`` (a reservoir state): ``loop_steps`` steps,
    the first ``loop_discard`` dropped (classifier.json's ``sections``); the rule that the orbit is not turning is applied to all
    the steps after the discard at once. None if the orbit diverges."""
    steps, discard = int(sections["loop_steps"]), int(sections["loop_discard"])
    with np.errstate(all="ignore"):
        res = loop.rollout(np.asarray(start, float)[None, :], steps)
    obs = res["observations"][:, 0, :]
    if res["diverged_at"] >= 0 or not np.all(np.isfinite(obs)) or obs.shape[0] < steps:
        return None
    return minima_minus_y(obs[discard:], sections["min_steps_per_minimum"])


def section_row(sequence, settings):
    """The row of a section sequence in sections.csv: its length (the number of minima of y), the extrema count of its
    first-return map, the map's gap and thickness, and its kind."""
    r = return_map_extrema(sequence, settings)
    return {
        "n_points": int(sequence.size),
        "count": r["count"],
        "gap": None if r["gap"] is None else round(r["gap"], 3),
        "thickness": None if r["thickness"] is None else round(r["thickness"], 3),
        "kind": kind_of(r["count"], r["gap"], r["thickness"], settings),
    }
