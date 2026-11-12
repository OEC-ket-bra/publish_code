"""The Rossler (a, c) plane read point by point -- the target and the barycentric mixture of three vertex models -- with the
census of the two equilibria, and the long sections and extrema counts of the first-return maps (spiral / screw / funnel).

* :func:`measure_truth_point`: the target at (a, c), read by :func:`rcbif.sweep.measure_point` from states of its record (where the
  record leaves, the label is 'diverged' and only the census of the equilibria is taken);
* :class:`Triangle`: the three vertex models (one readout each from its record; the reservoir and the input layer shared) and their
  mixture s' = sum_k w_k(a, c) tanh((A + W_in W_k) s + b), sum_k w_k = 1, w_k = 1 at vertex k (barycentric weights);
  :func:`measure_mixture_point` reads it at (a, c) by the same procedure from states evenly spread over the vertices' training states;
* :func:`fixed_point_summary`: the census entry standing for P1 (outer) or P2 (inner): its stability and its multipliers (the Hopf
  curves of the plane are where the complex pair crosses the unit circle);
* the sections: -y at the crossings of the plane x = x_P2 + offset with dx/dt > 0 (offset 0 is the section of Barrio et al. 2009;
  the orbit coming back from its excursion in z grazes that plane, which makes the first-return map jump, so the plane is taken
  a little to the right: ``section_offset`` of plane.json), and the extrema of the binned first-return map
  that stand out of its thickness -- 1 = spiral, 2 = screw, >= 3 = funnel; a gappy map = banded, a map that is no curve = scattered
  (:func:`return_map_extrema`, :func:`kind_of`).
"""

from __future__ import annotations

import numpy as np

from rcbif import rossler_ac as R
from rcbif import analysis, sweep
from rcbif.closed_loop import CloopMix
from rcbif.reference_map import ReferenceMap
from rcbif.run_reservoir import even_rows, reach_of
from rcbif.systems import Rossler, System, flow_map

# the first-return map s_n -> s_{n+1} of a section sequence (:func:`return_map_extrema`, :func:`kind_of`)
NBINS = 64  # equal-width bins of s_n over the sequence's range
MIN_COUNT = 5  # a bin with fewer points is empty
ETA = 0.01  # an extremum counts when the oscillation it makes exceeds this fraction of the range (and the map's thickness there)
GAP_BANDED = 0.3  # a map with more than this fraction of empty bins between its ends is banded
THICK_SCATTERED = 0.3  # a map thicker than this fraction of the range is not a curve: scattered
MIN_STEPS_PER_MINIMUM = 10  # an orbit with more minima of y than one per this many samples is not turning: no section


# ------------------------------------------------------------------------------------------------------------- the census
def fixed_point_summary(fps, name):
    """The census entry named ``name`` (P1 / P2): found, stable, the modulus and argument of its complex pair and its real multiplier
    (the three multipliers of largest modulus; for a loop these are the moving ones), and its readout."""
    cand = [f for f in fps if f["class"] == name]
    if not cand:
        return {f"{name}_found": False}
    f = cand[0]
    mu = np.asarray(f["multipliers"])
    mu = mu[np.argsort(-np.abs(mu))][:3]
    cp = mu[np.abs(mu.imag) > 1e-9]
    re = mu[np.abs(mu.imag) <= 1e-9]
    r = np.atleast_1d(f["readout"])
    return {
        f"{name}_found": True,
        f"{name}_stable": bool(f["stable"]),
        f"{name}_pair_mod": float(np.abs(cp[0])) if cp.size else None,
        f"{name}_pair_arg": float(abs(np.angle(cp[0]))) if cp.size else None,
        f"{name}_real": float(re.real[np.argmax(np.abs(re))]) if re.size else None,
        f"{name}_x": float(r[0]),
        f"{name}_y": float(r[1]),
        f"{name}_z": float(r[2]),
    }


def point_row(out, a, c):
    """One measured point: the rank-1 / rank-2 reading, the counts and the P1 / P2 census entries; and, separately, the rank-1
    attractor's end state (for the long sections) and the x maxima of its tail (for the bifurcation diagrams)."""
    p = out["point"]
    row = {
        "a": float(a),
        "c": float(c),
        "label": p["rank1_label"],
        "period": p.get("rank1_period"),
        "lambda1": p.get("rank1_lambda1"),
        "lambda2": p.get("rank1_lambda2"),
        "lambda3": p.get("rank1_lambda3"),
        "rank2_label": p.get("rank2_label"),
        "n_attractors": p["n_attractors"],
        "n_starts": p["n_starts"],
        "n_diverged": p["n_diverged"],
        "n_saturated": p["n_saturated"],
        "n_extensions": p.get("rank1_n_extensions"),
        **fixed_point_summary(out["fixed_points"], "P2"),
        **fixed_point_summary(out["fixed_points"], "P1"),
    }
    end = out["attractors"][0].get("end_state") if out["attractors"] else None
    sec = out["section"]
    return row, end, sec


# -------------------------------------------------------------------------------------------------------------- the target
def measure_truth_point(setup: R.Setup, a, c):
    u = R.record(setup, a, c)
    if u is None:
        ref = ReferenceMap(systems=[setup.system(a, c)], weights=[1.0], dt=setup.dt, substeps=setup.substeps, reach=1.0)
        fps = ref.fixed_points(1.0, ref.equilibrium_seeds(1.0))
        nm = R.namer(setup, a, c, 1.0)
        for f in fps:
            f["class"] = nm(f["readout"], [])
            f["stable"] = bool(f["max_modulus"] < 1.0)
        row = {
            "a": float(a),
            "c": float(c),
            "label": "diverged",
            "record": "leaves",
            **fixed_point_summary(fps, "P2"),
            **fixed_point_summary(fps, "P1"),
        }
        return row, None, np.zeros(0)
    w, n = setup.warm, setup.rows
    train = u[w : w + n]
    reach = reach_of(train)
    ref = ReferenceMap(
        systems=[setup.system(a, c)],
        weights=[1.0],
        dt=setup.dt,
        substeps=setup.substeps,
        reach=reach,
        training_series=train,
    )
    out = sweep.measure_point(
        ref,
        1.0,
        even_rows(train, setup.n_starts),
        setup.windows,
        setup.th,
        setup.channel,
        ref.equilibrium_seeds(1.0),
        namer=R.namer(setup, a, c, reach),
        keep_tails=1,
    )
    return point_row(out, a, c)


# ------------------------------------------------------------------------------------------------------------- the mixture
class Triangle:
    """The three vertex models and their barycentric mixture (see the module docstring)."""

    def __init__(self, setup: R.Setup, res, vertices):
        self.setup = setup
        self.res = res
        self.vertices = np.asarray(vertices, float)
        n = setup.rows
        W, S, T, reach, rows = [], [], [], [], []
        for a, c in self.vertices:
            u = R.record(setup, a, c)
            if u is None:
                raise ValueError(f"the record of the vertex ({a}, {c}) leaves")
            w_out, fit, Sv, Tv, info = R.train_single(setup, res, u)
            W.append(w_out)
            S.append(Sv[:n])
            T.append(Tv[:n])
            reach.append(reach_of(Tv[:n]))
            rows.append({"a": float(a), "c": float(c), "fit": fit, "reach": reach[-1], "readout": info})
        self.W = W
        self.S = np.vstack(S)
        self.T = np.vstack(T)
        self.reach = float(max(reach))
        self.vertex_rows = rows
        self.starts = even_rows(self.S, setup.n_starts)
        self._M = np.array([self.vertices[:, 0], self.vertices[:, 1], np.ones(3)])

    def weights(self, a, c):
        return np.linalg.solve(self._M, np.array([float(a), float(c), 1.0]))

    def loop(self, a, c):
        return CloopMix(
            self.res,
            self.W,
            self.weights(a, c),
            dt=self.setup.dt,
            th=self.setup.th,
            reach=self.reach,
            le_steps=self.setup.windows.le_steps,
            training_series=self.T,
        )

    def w_out(self, a, c):
        w = self.weights(a, c)
        return sum(wk * Wk for wk, Wk in zip(w, self.W))

    def moving_eigs(self, a, c):
        """The three eigenvalues of A + W_in W_out(a, c) that training moves (W_out(a, c) = sum_k w_k W_k): the root locus."""
        return self.res.moving_eigs(self.w_out(a, c))


def measure_mixture_point(tri, a, c):
    """The triangle's mixture at (a, c), read by the one procedure from the training starts. Newton starts from the origin of state
    space, four of the starts, and the states the reservoir reaches by listening to each of the target's equilibria at (a, c) (a
    constant input, for the records' warm-up length)."""
    setup = tri.setup
    loop = tri.loop(a, c)
    seeds = [np.zeros(loop.size)]
    seeds += list(even_rows(tri.starts, min(4, len(tri.starts))))
    seeds += [analysis.listen_seed(tri.res, v, setup.warm) for v in setup.system(a, c).equilibria().values()]
    out = sweep.measure_point(
        loop,
        1.0,
        tri.starts,
        setup.windows,
        setup.th,
        setup.channel,
        seeds,
        namer=R.namer(setup, a, c, tri.reach),
        keep_tails=1,
    )
    row, end, sec = point_row(out, a, c)
    w = tri.weights(a, c)
    row.update(
        w0=float(w[0]),
        w1=float(w[1]),
        w2=float(w[2]),
        sum_abs_w=float(np.abs(w).sum()),
        inside=bool(np.all(w >= -1e-12)),
    )
    return row, end, sec


# ------------------------------------------------------------------------------------------------------------- the sections
class BatchRossler(System):
    """Rossler with one (a, c) per row of the state stack (b common): a batch of points integrates as one long vector."""

    def __init__(self, a, c, b):
        self.a, self.c, self.b = np.asarray(a, float), np.asarray(c, float), float(b)

    def rhs(self, u):
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        return np.stack([-y - z, x + self.a * y, self.b + z * (x - self.c)], axis=-1)


def x_p2(a, c, b):
    """The x of the target's inner equilibrium P2 at (a, c), from which the section's plane is placed (nan before the fold
    c^2 = 4ab)."""
    eq = Rossler(a=a, b=b, c=c).equilibria()
    return float(eq["inner"][0]) if "inner" in eq else np.nan


def crossings_minus_y(series, xp):
    """-y at the crossings of the plane x = xp with dx/dt > 0 (x from <= xp to > xp between samples), linearly interpolated."""
    d = series[:, 0] - xp
    idx = np.flatnonzero((d[:-1] <= 0) & (d[1:] > 0))
    if idx.size == 0:
        return np.zeros(0)
    frac = -d[idx] / (d[idx + 1] - d[idx])
    y = series[idx, 1] + frac * (series[idx + 1, 1] - series[idx, 1])
    return -y


def minima_minus_y(series):
    """-y at the local minima of y (the samples 1 .. n - 2 with y below both neighbours), refined by the parabola through the
    three samples. A minimum of y lies on the plane dy/dt = x + a y = 0, which holds both equilibria, and is crossed there with
    d^2y/dt^2 = -y - z > 0: the condition of Barrio's crossing (dx/dt > 0), on the plane through P2 that also holds P1.

    An orbit with more than one minimum per ``MIN_STEPS_PER_MINIMUM`` samples is not turning (one turn of the Rossler orbit takes
    about 120 samples): it flickers from sample to sample, or rests on a fixed point and its minima are rounding errors. It has
    no section (an empty sequence, as an orbit that never reaches the plane x = x_P2)."""
    w = -series[:, 1]
    j = np.flatnonzero((w[1:-1] > w[:-2]) & (w[1:-1] >= w[2:])) + 1
    if j.size * MIN_STEPS_PER_MINIMUM > series.shape[0]:
        return np.zeros(0)
    return w[j] - 0.125 * (w[j + 1] - w[j - 1]) ** 2 / (w[j - 1] - 2.0 * w[j] + w[j + 1])


def section_name(section, offset):
    """How a section is called in the logs."""
    return f"x = x_P2 + {offset:g}" if section == "plane" else "minima of y"


def section_points(series, a, c, b, section, offset):
    """The section sequence of an orbit (rows: x, y, z) at (a, c): ``section`` 'plane' -- -y at the crossings of x = x_P2 +
    ``offset`` with dx/dt > 0 -- or 'minima_of_y' -- -y at the local minima of y (``offset`` unused)."""
    if section == "plane":
        return crossings_minus_y(series, x_p2(a, c, b) + offset)
    if section == "minima_of_y":
        return minima_minus_y(series)
    raise ValueError(f"unknown section {section!r}")


def return_map_extrema(s):
    """The extrema of the first-return map s_n -> s_{n+1} of a section sequence, read off its bin medians.

    The pairs (s_n, s_{n+1}) are put in ``NBINS`` equal-width bins of s_n; a bin with ``MIN_COUNT`` points or more has a median
    of s_{n+1} and a thickness: the spread (5th to 95th percentile) of s_{n+1} about the straight line fitted to the bin's points.
    A map that is one curve is thin; where the section cuts several sheets of the attractor the pairs lie on several curves, the
    medians jump between them from bin to bin, and the thickness is the distance between the sheets.

    The medians of the non-empty bins, in order, are one polyline. Its turning points are cancelled in pairs -- the pair with the
    smallest oscillation relative to its threshold first -- while the oscillation between two neighbouring turning points (or a
    turning point and an end) is below its threshold: the largest of ``ETA`` x the range and the thickness of the two bins they
    lie in. What remains are the extrema that stand out of the map's thickness where they lie.

    Returns ``count`` (None for a sequence too short, not finite, or with no bin of ``MIN_COUNT`` points), ``gap`` (the fraction
    of empty bins between the first and the last non-empty one), ``thickness`` (the 90th percentile of the bins' thickness, as a
    fraction of the range), and for the figures ``centres``, ``medians``, ``mask`` (the non-empty bins) and ``extrema`` (the bins
    of the counted extrema).
    """
    s = np.asarray(s, float)
    nothing = {
        "gap": None,
        "thickness": None,
        "centres": np.zeros(0),
        "medians": np.zeros(0),
        "mask": np.zeros(0, bool),
    }
    if s.size < 50 or not np.isfinite(s).all():
        return {"count": None, **nothing, "extrema": []}
    lo, hi = s.min(), s.max()
    span = hi - lo
    if span <= 0:
        return {"count": 0, **nothing, "gap": 0.0, "thickness": 0.0, "extrema": []}
    before, after = s[:-1], s[1:]
    edges = np.linspace(lo, hi, NBINS + 1)
    bin_of = np.clip(np.searchsorted(edges, before, side="right") - 1, 0, NBINS - 1)
    medians = np.full(NBINS, np.nan)
    thickness = np.zeros(NBINS)
    for j in np.flatnonzero(np.bincount(bin_of, minlength=NBINS) >= MIN_COUNT):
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
            [max(ETA * span, thickness[bins[i]], thickness[bins[j]]) for i, j in zip(kept[:-1], kept[1:])]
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


def kind_of(count, gap, thickness):
    """The kind of a first-return map from :func:`return_map_extrema`: escaped (no sequence), banded (gappy), scattered (too thick
    to be a curve), else by its extrema: 0 monotone, 1 spiral, 2 screw, 3 or more funnel."""
    if count is None:
        return "escaped"
    if gap > GAP_BANDED:
        return "banded"
    if thickness > THICK_SCATTERED:
        return "scattered"
    return {0: "monotone", 1: "spiral", 2: "screw"}.get(count, "funnel")


def truth_sections(
    setup: R.Setup, a, c, starts, offset, section="plane", target=2000, t_max=15000.0, t_discard=500.0, chunk=4000
):
    """The section sequence (:func:`section_points`: ``section`` 'plane', -y at the crossings of x = x_P2 + ``offset`` with
    dx/dt > 0, or 'minima_of_y') of the target at a batch of points (a_i, c_i) from ``starts`` (k x 3), integrated as one batch
    until every surviving point has ``target`` section points (``t_max`` at most) after ``t_discard`` time units. The orbit is
    read in chunks of ``chunk`` steps, each opened by the last state of the one before (and, for the minima, preceded by the state
    before it), so that no section point is lost or repeated between two chunks. Returns the sequences and which points
    escaped."""
    a = np.asarray(a, float)
    c = np.asarray(c, float)
    system = BatchRossler(a, c, setup.b)
    states = np.array(starts, float).reshape(-1, 3)
    k = states.shape[0]
    xp = [x_p2(ai, ci, setup.b) + offset for ai, ci in zip(a, c)]
    previous = None  # the state before the one that opens the chunk (for the minima)
    sequences = [[] for _ in range(k)]
    dead = np.zeros(k, bool)

    def advance(st):
        with np.errstate(all="ignore"):
            st = flow_map(system, st, setup.dt, setup.substeps)
        bad = ~np.all(np.isfinite(st), axis=1) | (np.abs(st).max(axis=1) > 1e3)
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
            if not dead[i]:
                if section == "plane":
                    sequences[i].append(crossings_minus_y(buf[:, i, :], xp[i]))
                elif (
                    section == "minima_of_y"
                ):  # the minima at the samples 0 .. chunk - 1 (the last opens the next chunk)
                    window = buf[:, i, :] if previous is None else np.vstack([previous[i][None, :], buf[:, i, :]])
                    sequences[i].append(minima_minus_y(window))
                else:
                    raise ValueError(f"unknown section {section!r}")
        previous = buf[chunk - 1].copy()
        t += chunk * setup.dt
        if min((sum(len(v) for v in sequences[i]) for i in range(k) if not dead[i]), default=target) >= target:
            break
    return [np.concatenate(v) if v else np.zeros(0) for v in sequences], dead


def loop_sections(loop, start, a, c, b, offset, section="plane", steps=250000, discard=10000):
    """The section sequence (:func:`section_points`; the plane is placed by the target's P2) of a loop's orbit from ``start`` (a
    reservoir state): ``steps`` steps, the first ``discard`` dropped. None if the orbit diverges."""
    with np.errstate(all="ignore"):
        res = loop.rollout(1.0, np.asarray(start, float)[None, :], steps)
    obs = res["observations"][:, 0, :]
    if res["diverged_at"] >= 0 or not np.all(np.isfinite(obs)) or obs.shape[0] < steps:
        return None
    return section_points(obs[discard:], a, c, b, section, offset)


def section_row(sequence):
    """The row of a section sequence in sections.csv: its length, the extrema count of its first-return map, the map's gap and
    thickness, and its kind."""
    r = return_map_extrema(sequence)
    return {
        "n_crossings": int(sequence.size),
        "count": r["count"],
        "gap": None if r["gap"] is None else round(r["gap"], 3),
        "thickness": None if r["thickness"] is None else round(r["thickness"], 3),
        "kind": kind_of(r["count"], r["gap"], r["thickness"]),
    }


# ------------------------------------------------------------------------------------------------- the bifurcation curves
def pair_real_part(a, c, which, b):
    """The real part of the complex pair of the target's Jacobian at P1 / P2 (nan when the equilibrium or the pair does not exist)."""
    system = Rossler(a=float(a), b=float(b), c=float(c))
    eq = system.equilibria().get({"P2": "inner", "P1": "outer"}[which])
    if eq is None:
        return np.nan
    ev = np.linalg.eigvals(system.jacobian(eq))
    cp = ev[np.abs(ev.imag) > 1e-12]
    return float(cp.real.max()) if cp.size else np.nan


def analytic_curves(b, a_range=(0.02, 0.40), c_range=(0.1, 12.0), dc=0.01):
    """The target's Hopf curves of P2 and P1 (a(c), from the zero of the real part of the complex pair, bracketed on a fine a grid and
    refined by bisection), the fold c = 2 sqrt(a b) and the Zero-Hopf point (b, 2b)."""
    from scipy.optimize import brentq

    out = {
        "fold": [[float(a), float(2.0 * np.sqrt(a * b))] for a in np.linspace(a_range[0], a_range[1], 200)],
        "zero_hopf": [b, 2.0 * b],
    }
    ag = np.linspace(0.001, 0.6, 1200)
    for which in ("P2", "P1"):
        pts = []
        for c in np.arange(c_range[0], c_range[1] + 1e-9, dc):
            f = np.array([pair_real_part(a, c, which, b) for a in ag])
            for k in np.flatnonzero(np.isfinite(f[:-1]) & np.isfinite(f[1:]) & (np.sign(f[:-1]) != np.sign(f[1:]))):
                pts.append(
                    [float(brentq(lambda a: pair_real_part(a, c, which, b), ag[k], ag[k + 1], xtol=1e-10)), float(c)]
                )
        out[f"hopf_{which}"] = pts
    return out


def census_crossings(rows, which):
    """Where the census's complex pair of P1 / P2 crosses the unit circle along a, row by row in c (linear interpolation of |mu| between
    neighbouring grid points where the entry is found): the model's Hopf curve, as (a, c) points."""
    by_c = {}
    for r in rows:
        if r.get(f"{which}_found") in (True, "True") and r.get(f"{which}_pair_mod") not in (None, ""):
            by_c.setdefault(round(float(r["c"]), 6), []).append((float(r["a"]), float(r[f"{which}_pair_mod"])))
    pts = []
    for c, lst in sorted(by_c.items()):
        lst.sort()
        for (a0, m0), (a1, m1) in zip(lst[:-1], lst[1:]):
            if (m0 - 1.0) * (m1 - 1.0) < 0 and a1 - a0 < 0.0201:
                pts.append([a0 + (1.0 - m0) * (a1 - a0) / (m1 - m0), c])
    return pts


# ------------------------------------------------------------------------------ the mixture's own fixed points, followed along c
def describe_fixed_point(tri, a, c, state, multipliers):
    """The columns of a fixed point of the mixture at (a, c) in the tables of its branches: the readout, the modulus and argument
    of the leading complex pair and the leading real multiplier (of the four leading multipliers), the rails fraction."""
    r = tri.loop(a, c).readout(state)
    mu = analysis.leading_multipliers(multipliers, 4)
    pair = mu[np.abs(mu.imag) > 1e-9]
    real = mu[np.abs(mu.imag) <= 1e-9].real
    return {
        "a": float(a),
        "c": float(c),
        "x": float(r[0]),
        "y": float(r[1]),
        "z": float(r[2]),
        "pair_mod": float(np.abs(pair[0])) if pair.size else None,
        "pair_arg": float(abs(np.angle(pair[0]))) if pair.size else None,
        "real": float(real[np.argmax(np.abs(real))]) if real.size else None,
        "rails": analysis.state_saturation(state),
    }


def track_column(tri, a, c_window, steps):
    """The mixture's own fixed points along the column a: the branch through the fixed point that stands for the target's P2 at the
    top of ``c_window``, followed downwards in c by :func:`rcbif.analysis.continue_branch` (``steps``: its ``first_step``,
    ``largest_step`` and ``smallest_step``). The branch turns at the mixture's fold and comes back up in c as the fixed point that
    stands for P1; it ends where it leaves the window or the records' box (the bounding box of the three training series, widened by
    a tenth of the reach on each side: the data say nothing about a fixed point beyond it). Between two consecutive points of it,

    * a change of sign of the heading is a fold, solved by :func:`rcbif.analysis.bifurcation_point` from the point nearer to it;
    * a crossing of 1 by the modulus of the leading complex pair is a Hopf point, solved by the same from the linear interpolation
      of the two points.

    Returns

    * the rows of the branch, one per point: its side (P2 before the fold, P1 after), the columns of
      :func:`describe_fixed_point`, stability, the heading (the component along c of the branch's unit tangent);
    * the bifurcation points, one row each: kind (fold / Hopf), side, the same columns there (at a fold the real multiplier is 1,
      at a Hopf point the pair's modulus), the c Newton started from, whether it converged, its residual, and the state;
    * the column's summary: the Hopf points of each side and the fold (those Newton converged on), the modulus of the complex pair
      on the fold, the number of points, the lowest c and why the branch ended.
    """
    setup = tri.setup
    eye = np.eye(tri.res.n)
    lo, hi = tri.T.min(axis=0) - 0.1 * tri.reach, tri.T.max(axis=0) + 0.1 * tri.reach
    column = {
        "a": float(a),
        "hopf": [],
        "hopf_P1": [],
        "fold": None,
        "pair_mod_at_fold": None,
        "n_points": 0,
        "lowest_c": None,
        "ended": None,
    }

    def family(state, c):
        return tri.loop(a, c).tangent(state, eye)

    def outside_records(state, c):
        r = tri.loop(a, c).readout(state)
        return None if np.all((r >= lo) & (r <= hi)) else "left the records' box"

    def bifurcation(kind, side, state, c_start):
        solved = analysis.bifurcation_point(family, state, [c_start], [kind])
        c = float(solved["parameters"][0])
        return {
            "kind": kind,
            "side": side,
            **describe_fixed_point(tri, a, c, solved["state"], np.linalg.eigvals(family(solved["state"], c)[1])),
            "c_start": float(c_start),
            "converged": bool(solved["converged"]),
            "residual": float(solved["residual"]),
            "state": solved["state"],
        }

    c_top = float(c_window[1])
    equilibria = setup.system(a, c_top).equilibria()
    if "inner" not in equilibria:
        return [], [], {**column, "ended": "the target has no equilibrium at the top of the window"}
    start, converged, _ = analysis.fixed_point(
        tri.loop(a, c_top), 1.0, analysis.listen_seed(tri.res, equilibria["inner"], setup.warm)
    )
    if not converged:
        return [], [], {**column, "ended": "no fixed point at the top of the window"}
    points, ended = analysis.continue_branch(family, start, c_top, -1.0, c_window, stop=outside_records, **steps)

    rows, bifurcations, side = [], [], "P2"
    for k, point in enumerate(points):
        here = describe_fixed_point(tri, a, point["parameter"], point["state"], point["multipliers"])
        if k > 0:
            before, side_before = points[k - 1], side
            if before["heading"] * point["heading"] < 0:
                nearer = min((before, point), key=lambda q: abs(q["heading"]))
                bifurcations.append(bifurcation("fold", "", nearer["state"], nearer["parameter"]))
                side = "P1" if side == "P2" else "P2"
            m0, m1 = rows[-1]["pair_mod"], here["pair_mod"]
            if m0 is not None and m1 is not None and (m0 - 1.0) * (m1 - 1.0) < 0:
                w = (1.0 - m0) / (m1 - m0)
                bifurcations.append(
                    bifurcation(
                        "hopf",
                        side_before if w < 0.5 else side,
                        before["state"] + w * (point["state"] - before["state"]),
                        before["parameter"] + w * (point["parameter"] - before["parameter"]),
                    )
                )
        stable = bool(np.abs(point["multipliers"]).max() < 1.0)
        rows.append({"side": side, **here, "stable": stable, "heading": point["heading"]})

    solved = [b for b in bifurcations if b["converged"]]
    folds = [b for b in solved if b["kind"] == "fold"]
    column.update(
        hopf=[b["c"] for b in solved if b["kind"] == "hopf" and b["side"] == "P2"],
        hopf_P1=[b["c"] for b in solved if b["kind"] == "hopf" and b["side"] == "P1"],
        fold=folds[0]["c"] if folds else None,
        pair_mod_at_fold=folds[0]["pair_mod"] if folds else None,
        n_points=len(rows),
        lowest_c=min(r["c"] for r in rows),
        ended=ended,
    )
    return rows, bifurcations, column


def zero_hopf_point(tri, bifurcations):
    """The mixture's own Zero-Hopf point: on its fold, where the complex pair lies on the unit circle. It is bracketed by the
    folds (rows of :func:`track_column`) of two neighbouring columns whose complex pair's moduli lie on either side of 1, and solved
    by :func:`rcbif.analysis.bifurcation_point` in (a, c) with both conditions, from the linear interpolation of the two folds.
    Returns the row of the point (the columns of :func:`describe_fixed_point`, the (a, c) Newton started from, whether it converged,
    its residual); None when no two neighbouring folds bracket it."""
    eye = np.eye(tri.res.n)

    def family(state, a, c):
        return tri.loop(a, c).tangent(state, eye)

    folds = sorted(
        (b for b in bifurcations if b["kind"] == "fold" and b["converged"] and b["pair_mod"] is not None),
        key=lambda b: b["a"],
    )
    for f0, f1 in zip(folds[:-1], folds[1:]):
        if (f0["pair_mod"] - 1.0) * (f1["pair_mod"] - 1.0) < 0:
            w = (1.0 - f0["pair_mod"]) / (f1["pair_mod"] - f0["pair_mod"])
            a_start, c_start = f0["a"] + w * (f1["a"] - f0["a"]), f0["c"] + w * (f1["c"] - f0["c"])
            solved = analysis.bifurcation_point(
                family, f0["state"] + w * (f1["state"] - f0["state"]), [a_start, c_start], ["fold", "hopf"]
            )
            a, c = (float(v) for v in solved["parameters"])
            return {
                **describe_fixed_point(tri, a, c, solved["state"], np.linalg.eigvals(family(solved["state"], a, c)[1])),
                "a_start": float(a_start),
                "c_start": float(c_start),
                "converged": bool(solved["converged"]),
                "residual": float(solved["residual"]),
            }
    return None
