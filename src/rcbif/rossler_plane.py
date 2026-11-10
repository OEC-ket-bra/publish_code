"""The Rossler (a, c) plane read point by point -- the target and the barycentric mixture of three vertex models -- with the
census of the two equilibria, and the long sections and extrema counts of the first-return maps (spiral / screw / funnel).

* :func:`measure_truth_point`: the target at (a, c), read by :func:`rcbif.sweep.measure_point` from states of its record (where the
  record leaves, the label is 'diverged' and only the census of the equilibria is taken);
* :class:`Triangle`: the three vertex models (one readout each from its record; the reservoir and the input layer shared) and their
  mixture s' = sum_k w_k(a, c) tanh((A + W_in W_k) s + b), sum_k w_k = 1, w_k = 1 at vertex k (barycentric weights);
  :func:`measure_mixture_point` reads it at (a, c) by the same procedure from states evenly spread over the vertices' training states;
* :func:`fixed_point_summary`: the census entry standing for P1 (outer) or P2 (inner): its stability and its multipliers (the Hopf
  curves of the plane are where the complex pair crosses the unit circle);
* the sections (Barrio et al. 2009): -y at the crossings of x = x_P2 with dx/dt > 0, and the extrema of the binned first-return map
  after a persistence filter -- 1 = spiral, 2 = screw, >= 3 = funnel, a gappy map = banded (:func:`return_map_extrema`, :func:`kind_of`).
"""

from __future__ import annotations

import numpy as np

from rcbif import rossler_ac as R
from rcbif import analysis, sweep
from rcbif.classify import section
from rcbif.closed_loop import CloopMix
from rcbif.reference_map import ReferenceMap
from rcbif.run_reservoir import even_rows, reach_of
from rcbif.systems import Rossler, System, flow_map

ETA = 0.01  # the persistence of an extremum, as a fraction of the sequence's range
NBINS, MIN_COUNT, GAP_BANDED = 64, 5, 0.3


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
    sec = out["stored"].get("section", np.zeros(0))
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
    space, four of the starts, the target's equilibria at (a, c) pulled back through the readout, and the points along the
    observation's axes pulled back the same way."""
    setup = tri.setup
    loop = tri.loop(a, c)
    seeds = [np.zeros(loop.size)]
    seeds += list(even_rows(tri.starts, min(4, len(tri.starts))))
    seeds += analysis.pinv_seeds(loop.w_out, list(setup.system(a, c).equilibria().values()))
    seeds += analysis.pinv_seeds(loop.w_out, analysis.axis_points(loop.w_out.shape[0], loop.reach))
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
    """The x of the target's inner equilibrium P2 at (a, c), where Barrio's section is taken (nan before the fold c^2 = 4ab)."""
    eq = Rossler(a=a, b=b, c=c).equilibria()
    return float(eq["inner"][0]) if "inner" in eq else np.nan


def crossings_minus_y(series, xp):
    """-y at the crossings of x = xp with dx/dt > 0 (x from <= xp to > xp between samples), linearly interpolated (Barrio's section)."""
    d = series[:, 0] - xp
    idx = np.flatnonzero((d[:-1] <= 0) & (d[1:] > 0))
    if idx.size == 0:
        return np.zeros(0)
    frac = -d[idx] / (d[idx + 1] - d[idx])
    y = series[idx, 1] + frac * (series[idx + 1, 1] - series[idx, 1])
    return -y


def return_map_extrema(s, eta=ETA, nbins=NBINS, min_count=MIN_COUNT):
    """Extrema of the binned first-return map s_n -> s_{n+1}: equal-width bins over the range of s, bins with fewer than ``min_count``
    points empty, the bin medians joined piecewise (pieces break at empty bins), turning points counted after removing, smallest first,
    adjacent oscillations lower than ``eta`` x range. Returns dict(count, gap, n_pieces, centres, medians, mask, extrema); ``gap`` is
    the fraction of empty bins between the first and the last non-empty one."""
    s = np.asarray(s, float)
    if s.size < 50 or not np.isfinite(s).all():
        return {
            "count": None,
            "gap": None,
            "n_pieces": 0,
            "centres": np.zeros(0),
            "medians": np.zeros(0),
            "mask": np.zeros(0, bool),
            "extrema": [],
        }
    lo, hi = s.min(), s.max()
    rng = hi - lo
    if rng <= 0:
        return {
            "count": 0,
            "gap": 0.0,
            "n_pieces": 1,
            "centres": np.array([lo]),
            "medians": np.array([lo]),
            "mask": np.ones(1, bool),
            "extrema": [],
        }
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.clip(np.searchsorted(edges, s[:-1], side="right") - 1, 0, nbins - 1)
    nxt = s[1:]
    centres = 0.5 * (edges[:-1] + edges[1:])
    medians = np.full(nbins, np.nan)
    counts = np.bincount(idx, minlength=nbins)
    for j in np.flatnonzero(counts >= min_count):
        medians[j] = np.median(nxt[idx == j])
    mask = np.isfinite(medians)
    nz = np.flatnonzero(mask)
    gap = float(1.0 - nz.size / (nz[-1] - nz[0] + 1)) if nz.size else 1.0
    pieces, start = [], None
    for j in range(nbins + 1):
        if j < nbins and mask[j]:
            start = j if start is None else start
        elif start is not None:
            pieces.append((start, j))
            start = None
    count, extrema = 0, []
    for p, q in pieces:
        y = medians[p:q]
        if y.size < 3:
            continue
        sgn = np.sign(np.diff(y))
        for i in range(1, sgn.size):
            if sgn[i] == 0:
                sgn[i] = sgn[i - 1]
        turns = [i for i in range(1, sgn.size) if sgn[i] != sgn[i - 1] and sgn[i - 1] != 0]
        pts = [0] + turns + [y.size - 1]
        while len(pts) > 2:
            amps = [abs(y[pts[i + 1]] - y[pts[i]]) for i in range(len(pts) - 1)]
            i = int(np.argmin(amps))
            if amps[i] >= eta * rng:
                break
            interior = [m for m in (i, i + 1) if 0 < m < len(pts) - 1]
            if not interior:
                break
            for m in sorted(interior, reverse=True):
                del pts[m]
            kept = pts[1:-1]
            pts = [0] + [m for n_, m in enumerate(kept) if (n_ == 0 or np.sign(y[m] - y[pts[n_]]) != 0)] + [y.size - 1]
            changed = True
            while changed and len(pts) > 2:
                changed = False
                for m in range(1, len(pts) - 1):
                    if np.sign(y[pts[m]] - y[pts[m - 1]]) == np.sign(y[pts[m + 1]] - y[pts[m]]):
                        del pts[m]
                        changed = True
                        break
        inner = pts[1:-1]
        count += len(inner)
        extrema += [p + m for m in inner]
    return {
        "count": count,
        "gap": gap,
        "n_pieces": len(pieces),
        "centres": centres,
        "medians": medians,
        "mask": mask,
        "extrema": extrema,
    }


def kind_of(count, gap):
    if count is None:
        return "escaped"
    if gap is not None and gap > GAP_BANDED:
        return "banded"
    return {0: "monotone", 1: "spiral", 2: "screw"}.get(count, "funnel")


def truth_sections(setup: R.Setup, a, c, starts, target=2000, t_max=15000.0, t_discard=500.0, chunk=4000, tail=0):
    """Both section sequences (x maxima; Barrio's -y) of the target at a batch of points (a_i, c_i) from ``starts`` (k x 3), integrated as
    one batch until every surviving point has ``target`` x maxima (``t_max`` at most) after ``t_discard`` time units; with ``tail`` > 0
    also the last ``tail`` states of every point (at most ``chunk``: the orbit's tail, for the figures), else None."""
    a = np.asarray(a, float)
    c = np.asarray(c, float)
    sysm = BatchRossler(a, c, setup.b)
    states = np.array(starts, float).reshape(-1, 3)
    k = states.shape[0]
    xp = [x_p2(ai, ci, setup.b) for ai, ci in zip(a, c)]
    xs = [[] for _ in range(k)]
    ys = [[] for _ in range(k)]
    dead = np.zeros(k, bool)

    def advance(st):
        with np.errstate(all="ignore"):
            st = flow_map(sysm, st, setup.dt, setup.substeps)
        bad = ~np.all(np.isfinite(st), axis=1) | (np.abs(st).max(axis=1) > 1e3)
        if bad.any():
            dead[bad] = True
            st[bad] = 0.0
        return st

    for _ in range(int(round(t_discard / setup.dt))):
        states = advance(states)
    t = 0.0
    buf = np.empty((chunk, k, 3))
    while t < t_max:
        for j in range(chunk):
            states = advance(states)
            buf[j] = states
        for i in range(k):
            if not dead[i]:
                ser = buf[:, i, :]
                xs[i].append(section(ser, 0)[0])
                ys[i].append(crossings_minus_y(ser, xp[i]))
        t += chunk * setup.dt
        have = min((sum(len(v) for v in xs[i]) for i in range(k) if not dead[i]), default=target)
        if have >= target:
            break
    tails = [buf[-int(tail) :, i, :].copy() for i in range(k)] if tail > 0 else None
    return (
        [np.concatenate(v) if v else np.zeros(0) for v in xs],
        [np.concatenate(v) if v else np.zeros(0) for v in ys],
        dead,
        tails,
    )


def loop_sections(loop, start, a, c, b, steps=250000, discard=10000, tail=0):
    """Both section sequences of a loop's orbit from ``start`` (a reservoir state): ``steps`` steps, the first ``discard`` dropped; with
    ``tail`` > 0 also the last ``tail`` observations (the orbit's tail), else None. (None, None, None) if the orbit diverges."""
    with np.errstate(all="ignore"):
        res = loop.rollout(1.0, np.asarray(start, float)[None, :], steps)
    obs = res["observations"][:, 0, :]
    if res["diverged_at"] >= 0 or not np.all(np.isfinite(obs)) or obs.shape[0] < steps:
        return None, None, None
    o = obs[discard:]
    return section(o, 0)[0], crossings_minus_y(o, x_p2(a, c, b)), (o[-int(tail) :].copy() if tail > 0 else None)


def section_row(xs, ys):
    """The extrema counts and kinds of both sequences."""
    row = {"n_xmax": int(xs.size), "n_ycross": int(ys.size)}
    for tag, seq in (("x", xs), ("y", ys)):
        r = return_map_extrema(seq)
        row[f"count_{tag}"] = r["count"]
        row[f"gap_{tag}"] = None if r["gap"] is None else round(r["gap"], 3)
        row[f"kind_{tag}"] = kind_of(r["count"], r["gap"])
    return row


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


# ------------------------------------------------------------------------------ the mixture's own fixed points, tracked downwards in c
def track_fixed_points(tri, a, c_values, n_starts=4, bisections=7):
    """The mixture's fixed points at (a, c) for the ``c_values`` of one column, taken downwards (continuation: every fixed point found
    at one c seeds Newton at the next, besides the standard seeds -- the origin of state space, ``n_starts`` training states and the
    pseudo-inverse images of the target's equilibria where they exist). The census of the plane runs names a fixed point by the target's
    equilibrium it stands for and so records nothing below the target's fold; this follows the RC's own. One row per fixed point: its
    readout, the modulus and argument of its complex pair and its real multiplier of largest modulus, stability, the rails fraction,
    the census name (P2 / P1 / other) and whether it lies within the records' box (the bounding box of the three training series, widened
    by a tenth of the reach on each side: a fixed point outside it is a spurious one the data say nothing about, kept in the table but
    left out of the events). When the fixed points within the box (two or more) are lost between one grid point and the next below, the
    fold is refined by ``bisections`` halvings of that interval (the last fixed points seeding Newton each time), and returned with the
    rows as the midpoint of the final interval, with the inner fixed point's complex-pair modulus at its last position; None otherwise."""
    starts = even_rows(tri.starts, n_starts)
    lo, hi = tri.T.min(axis=0) - 0.1 * tri.reach, tri.T.max(axis=0) + 0.1 * tri.reach

    def at(c, prev):
        loop = tri.loop(a, c)
        nm = R.namer(tri.setup, a, c, tri.reach)
        seeds = [np.zeros(loop.size)] + list(starts) + [f["state"] for f in prev]
        seeds += analysis.pinv_seeds(loop.w_out, tri.setup.system(a, c).equilibria().values())
        fps = analysis.find_fixed_points(loop, 1.0, seeds)
        out = []
        for f in sorted(fps, key=lambda f: float(f["readout"][0])):
            r = f["readout"]
            mu = analysis.leading_multipliers(f["multipliers"], 4)
            cp = mu[np.abs(mu.imag) > 1e-9]
            re = mu[np.abs(mu.imag) <= 1e-9]
            out.append(
                {
                    "a": float(a),
                    "c": float(c),
                    "n_at_point": len(fps),
                    "name": nm(r, []),
                    "x": float(r[0]),
                    "y": float(r[1]),
                    "z": float(r[2]),
                    "stable": bool(f["max_modulus"] < 1.0),
                    "pair_mod": float(np.abs(cp[0])) if cp.size else None,
                    "pair_arg": float(abs(np.angle(cp[0]))) if cp.size else None,
                    "real": float(re.real[np.argmax(np.abs(re))]) if re.size else None,
                    "rails": float(f["saturation"]),
                    "within_box": bool(np.all((r >= lo) & (r <= hi))),
                }
            )
        return fps, out

    grid = sorted(float(v) for v in c_values)[::-1]
    rows, prev, fold, last_with, last_fps = [], [], None, None, []
    for c in grid:
        fps, out = at(c, prev)
        rows += out
        prev = fps
        if sum(r["within_box"] for r in out) >= 2:
            last_with, last_fps = c, fps
    if last_with is not None and any(c < last_with for c in grid):
        c_hi, c_lo, fps_hi = last_with, max(c for c in grid if c < last_with), last_fps
        if not any(
            r["c"] == c_lo and r["within_box"] for r in rows
        ):  # none within the box at the grid point below: a fold between
            inner = min((r for r in rows if r["c"] == last_with and r["within_box"]), key=lambda r: r["x"])
            for _ in range(bisections):
                mid = 0.5 * (c_hi + c_lo)
                fps, out = at(mid, fps_hi)
                if sum(r["within_box"] for r in out) >= 2:
                    c_hi, fps_hi = mid, fps
                    inner = min((r for r in out if r["within_box"]), key=lambda r: r["x"])
                else:
                    c_lo = mid
            fold = {
                "c": round(0.5 * (c_hi + c_lo), 5),
                "c_with": round(c_hi, 5),
                "c_without": round(c_lo, 5),
                "inner_pair_mod": inner["pair_mod"],
                "inner_stable": inner["stable"],
            }
    return rows, fold


def column_events(rows, c_values, fold_refined=None):
    """The events of one column of :func:`track_fixed_points`, from the fixed points within the records' box: the Hopf points of the
    inner fixed point (the smallest x at each c): the c where its complex pair's modulus crosses 1, interpolated between neighbouring
    grid points; the fold: the midpoint between the lowest c with any fixed point and the grid point below it, when two fixed points
    exist at that lowest c and the grid goes on below (None otherwise) -- replaced by ``fold_refined`` (the bisection of
    :func:`track_fixed_points`) when given; the lowest c with a fixed point and how many there are."""
    by_c = {}
    for r in rows:
        if r.get("within_box", True):
            by_c.setdefault(r["c"], []).append(r)
    grid = sorted(float(v) for v in c_values)
    step = float(np.min(np.diff(grid))) if len(grid) > 1 else 0.0
    cs = sorted(by_c)
    inner = {c: min(by_c[c], key=lambda r: r["x"]) for c in cs}
    hopf = []
    for c0, c1 in zip(cs[:-1], cs[1:]):
        m0, m1 = inner[c0]["pair_mod"], inner[c1]["pair_mod"]
        if m0 is not None and m1 is not None and (m0 - 1.0) * (m1 - 1.0) < 0 and c1 - c0 < 1.5 * step:
            hopf.append(round(c0 + (1.0 - m0) * (c1 - c0) / (m1 - m0), 4))
    fold = None
    lowest = cs[0] if cs else None
    n_lowest = len(by_c[cs[0]]) if cs else 0
    if cs and n_lowest >= 2:
        below = [c for c in grid if c < cs[0]]
        if below:
            fold = round(0.5 * (cs[0] + max(below)), 4)
    ev = {
        "a": rows[0]["a"] if rows else None,
        "hopf": hopf,
        "fold": fold,
        "lowest_c": lowest,
        "n_at_lowest": n_lowest,
        "n_c": len(cs),
        "n_outside_box": sum(not r.get("within_box", True) for r in rows),
    }
    if fold_refined is not None:
        ev.update(
            fold=fold_refined["c"],
            fold_grid=fold,
            fold_interval=[fold_refined["c_without"], fold_refined["c_with"]],
            inner_pair_mod_at_fold=fold_refined["inner_pair_mod"],
            inner_stable_at_fold=fold_refined["inner_stable"],
        )
    return ev


def zero_hopf_of(events):
    """The mixture's own Zero-Hopf point, as (point, how): the point of the fold where the inner fixed point's complex pair has modulus 1
    (``inner_pair_mod_at_fold`` crossing 1 between neighbouring columns, a and the fold's c linearly interpolated); failing that (no
    refined fold), where the difference Hopf - fold changes sign between neighbouring columns. (None, None) when neither happens."""
    ev = sorted(events, key=lambda e: e["a"])
    on_fold = [
        (e["a"], e["fold"], e["inner_pair_mod_at_fold"])
        for e in ev
        if e.get("fold") is not None and e.get("inner_pair_mod_at_fold") is not None
    ]
    for (a0, f0, m0), (a1, f1, m1) in zip(on_fold[:-1], on_fold[1:]):
        if (m0 - 1.0) * (m1 - 1.0) <= 0 and m0 != m1 and a1 - a0 < 1.5 * min(np.diff([q[0] for q in on_fold])):
            t = (1.0 - m0) / (m1 - m0)
            return [
                round(a0 + t * (a1 - a0), 4),
                round(f0 + t * (f1 - f0), 4),
            ], "the inner fixed point's complex pair reaches modulus 1 on the fold"
    pts = [(e["a"], min(e["hopf"]), e["fold"]) for e in ev if e["hopf"] and e["fold"] is not None]
    for (a0, h0, f0), (a1, h1, f1) in zip(pts[:-1], pts[1:]):
        d0, d1 = h0 - f0, h1 - f1
        if d0 * d1 <= 0 and d0 != d1:
            t = d0 / (d0 - d1)
            return [
                round(a0 + t * (a1 - a0), 4),
                round(f0 + t * (f1 - f0), 4),
            ], "the difference Hopf - fold changes sign between columns"
    return None, None
