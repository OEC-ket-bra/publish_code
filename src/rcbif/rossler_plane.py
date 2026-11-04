"""The Rossler (a, c) plane read point by point -- the target and the barycentric mixture of three vertex models -- with the
census of the two equilibria, and the long sections and extrema counts of the first-return maps (spiral / screw / funnel).

* :func:`measure_truth_point`: the target at (a, c), read by :func:`rcbif.sweep.measure_point` from 8 states of its record from
  (0.5, 0, 0) (where the record leaves, the label is 'diverged' and only the census of the equilibria is taken);
* :class:`Triangle`: the three vertex models (one readout each from its record; the reservoir and the input layer shared) and their
  mixture s' = sum_k w_k(a, c) tanh((A + W_in W_k) s + b), sum_k w_k = 1, w_k = 1 at vertex k (barycentric weights);
  :func:`measure_mixture_point` reads it at (a, c) by the same procedure from 8 states evenly spread over the vertices' training states;
* :func:`fixed_point_summary`: the census entry standing for P1 (outer) or P2 (inner): its stability and its multipliers (the Hopf
  curves of the plane are where the complex pair crosses the unit circle);
* the sections (Barrio et al. 2009): -y at the crossings of x = x_P2 with dx/dt > 0, and the extrema of the binned first-return map
  after a persistence filter -- 1 = spiral, 2 = screw, >= 3 = funnel, a gappy map = banded (:func:`return_map_extrema`, :func:`kind_of`).
"""

from __future__ import annotations

import time

import numpy as np

from rcbif import rossler_ac as R
from rcbif import sweep
from rcbif.classify import section
from rcbif.reference_map import ReferenceMap
from rcbif.systems import System, flow_map

ETA = 0.01                    # the persistence of an extremum, as a fraction of the sequence's range
NBINS, MIN_COUNT, GAP_BANDED = 64, 5, 0.3


# ------------------------------------------------------------------------------------------------------------- the census
def fixed_point_summary(fps, name):
    """The census entry named ``name`` (P1 / P2): found, stable, the modulus and argument of its complex pair and its real multiplier
    (the three multipliers of largest modulus; for a loop these are the moving ones), and its readout."""
    cand = [f for f in fps if f["class"] == name]
    if not cand:
        return {f"{name}_found": False}
    f = cand[0]; mu = np.asarray(f["multipliers"]); mu = mu[np.argsort(-np.abs(mu))][:3]; cp = mu[np.abs(mu.imag) > 1e-9]; re = mu[np.abs(mu.imag) <= 1e-9]
    r = np.atleast_1d(f["readout"])
    return {f"{name}_found": True, f"{name}_stable": bool(f["stable"]), f"{name}_pair_mod": float(np.abs(cp[0])) if cp.size else None,
            f"{name}_pair_arg": float(abs(np.angle(cp[0]))) if cp.size else None, f"{name}_real": float(re.real[np.argmax(np.abs(re))]) if re.size else None,
            f"{name}_x": float(r[0]), f"{name}_y": float(r[1]), f"{name}_z": float(r[2])}


def point_row(out, a, c):
    """One measured point: the rank-1 / rank-2 reading, the counts and the P1 / P2 census entries; and, separately, the rank-1
    attractor's end state (for the long sections) and the x maxima of its tail (for the bifurcation diagrams)."""
    p = out["point"]
    row = {"a": float(a), "c": float(c), "label": p["rank1_label"], "period": p.get("rank1_period"), "lambda1": p.get("rank1_lambda1"),
           "lambda2": p.get("rank1_lambda2"), "lambda3": p.get("rank1_lambda3"), "rank2_label": p.get("rank2_label"), "n_attractors": p["n_attractors"],
           "n_starts": p["n_starts"], "n_diverged": p["n_diverged"], "n_saturated": p["n_saturated"], "n_extensions": p.get("rank1_n_extensions"),
           **fixed_point_summary(out["fixed_points"], "P2"), **fixed_point_summary(out["fixed_points"], "P1")}
    end = out["attractors"][0].get("end_state") if out["attractors"] else None
    sec = out["stored"].get("section", np.zeros(0))
    return row, end, sec


# -------------------------------------------------------------------------------------------------------------- the target
def measure_truth_point(a, c, rec=R.RECORD, windows=R.WINDOWS):
    u = R.record(a, c, rec)
    if u is None:
        ref = ReferenceMap(systems=[R.system(a, c)], weights=[1.0], dt=R.DT, substeps=R.SUBSTEPS, reach=1.0)
        fps = ref.fixed_points(1.0, ref.equilibrium_seeds(1.0)); nm = R.namer(a, c, 1.0)
        for f in fps:
            f["class"] = nm(f["readout"], []); f["stable"] = bool(f["max_modulus"] < 1.0)
        row = {"a": float(a), "c": float(c), "label": "diverged", "record": "leaves", **fixed_point_summary(fps, "P2"), **fixed_point_summary(fps, "P1")}
        return row, None, np.zeros(0)
    w, n = rec["warm"], rec["rows"]; train = u[w: w + n]; reach = R.reach_of(train)
    ref = ReferenceMap(systems=[R.system(a, c)], weights=[1.0], dt=R.DT, substeps=R.SUBSTEPS, reach=reach, training_series=train)
    out = sweep.measure_point(ref, 1.0, train[R.even_rows(n)], windows, R.thresholds(), R.CHANNEL, namer=R.namer(a, c, reach), keep_tails=1)
    return point_row(out, a, c)


# ------------------------------------------------------------------------------------------------------------- the mixture
class Triangle:
    """The three vertex models and their barycentric mixture (see the module docstring)."""

    def __init__(self, res, vertices, rec=R.RECORD):
        self.res = res; self.vertices = np.asarray(vertices, float); n = rec["rows"]; W, S, T, reach, rows = [], [], [], [], []
        for a, c in self.vertices:
            u = R.record(a, c, rec)
            if u is None:
                raise ValueError(f"the record of the vertex ({a}, {c}) leaves")
            w_out, fit, Sv, Tv = R.train_single(res, a, c, u, rec)
            W.append(w_out); S.append(Sv[:n]); T.append(Tv[:n]); reach.append(R.reach_of(Tv[:n])); rows.append({"a": float(a), "c": float(c), "fit": fit, "reach": reach[-1]})
        self.W = W; self.S = np.vstack(S); self.T = np.vstack(T); self.reach = float(max(reach)); self.vertex_rows = rows
        self.starts = self.S[R.even_rows(self.S.shape[0])]
        self._M = np.array([self.vertices[:, 0], self.vertices[:, 1], np.ones(3)])

    def weights(self, a, c):
        return np.linalg.solve(self._M, np.array([float(a), float(c), 1.0]))

    def loop(self, a, c, windows=R.WINDOWS):
        from rcbif.mixing import Loop
        return Loop(self.res, self.W, self.weights(a, c), dt=R.DT, th=R.thresholds(), reach=self.reach, le_steps=windows.le_steps, training_series=self.T)

    def w_out(self, a, c):
        w = self.weights(a, c); return sum(wk * Wk for wk, Wk in zip(w, self.W))

    def moving_eigs(self, a, c):
        """The three eigenvalues of A + W_in W_out(a, c) that training moves (W_out(a, c) = sum_k w_k W_k): the root locus."""
        return self.res.moving_eigs(self.w_out(a, c))


def measure_mixture_point(tri, a, c, windows=R.WINDOWS):
    loop = tri.loop(a, c, windows)
    out = sweep.measure_point(loop, 1.0, tri.starts, windows, R.thresholds(), R.CHANNEL, target_equilibria=[q for q in R.equilibria(a, c) if q is not None],
                              namer=R.namer(a, c, tri.reach), keep_tails=1)
    row, end, sec = point_row(out, a, c); w = tri.weights(a, c)
    row.update(w0=float(w[0]), w1=float(w[1]), w2=float(w[2]), sum_abs_w=float(np.abs(w).sum()), inside=bool(np.all(w >= -1e-12)))
    return row, end, sec


# ------------------------------------------------------------------------------------------------------------- the sections
class BatchRossler(System):
    """Rossler with one (a, c) per row of the state stack (b common): a batch of points integrates as one long vector."""

    def __init__(self, a, c, b=R.B):
        object.__setattr__(self, "a", np.asarray(a, float)); object.__setattr__(self, "c", np.asarray(c, float)); object.__setattr__(self, "b", float(b))
        object.__setattr__(self, "name", "BatchRossler"); object.__setattr__(self, "params", {"b": float(b), "n": int(self.a.size)}); object.__setattr__(self, "canonical_ic", (1.0, 1.0, 1.0))

    def rhs(self, u):
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        return np.stack([-y - z, x + self.a * y, self.b + z * (x - self.c)], axis=-1)


def x_p2(a, c):
    a = np.asarray(a, float); c = np.asarray(c, float); return (c - np.sqrt(c * c - 4.0 * a * R.B)) / 2.0


def crossings_minus_y(series, xp):
    """-y at the crossings of x = xp with dx/dt > 0 (x from <= xp to > xp between samples), linearly interpolated (Barrio's section)."""
    d = series[:, 0] - xp; idx = np.flatnonzero((d[:-1] <= 0) & (d[1:] > 0))
    if idx.size == 0:
        return np.zeros(0)
    frac = -d[idx] / (d[idx + 1] - d[idx]); y = series[idx, 1] + frac * (series[idx + 1, 1] - series[idx, 1]); return -y


def return_map_extrema(s, eta=ETA, nbins=NBINS, min_count=MIN_COUNT):
    """Extrema of the binned first-return map s_n -> s_{n+1}: equal-width bins over the range of s, bins with fewer than ``min_count``
    points empty, the bin medians joined piecewise (pieces break at empty bins), turning points counted after removing, smallest first,
    adjacent oscillations lower than ``eta`` x range. Returns dict(count, gap, n_pieces, centres, medians, mask, extrema); ``gap`` is
    the fraction of empty bins between the first and the last non-empty one."""
    s = np.asarray(s, float)
    if s.size < 50 or not np.isfinite(s).all():
        return {"count": None, "gap": None, "n_pieces": 0, "centres": np.zeros(0), "medians": np.zeros(0), "mask": np.zeros(0, bool), "extrema": []}
    lo, hi = s.min(), s.max(); rng = hi - lo
    if rng <= 0:
        return {"count": 0, "gap": 0.0, "n_pieces": 1, "centres": np.array([lo]), "medians": np.array([lo]), "mask": np.ones(1, bool), "extrema": []}
    edges = np.linspace(lo, hi, nbins + 1); idx = np.clip(np.searchsorted(edges, s[:-1], side="right") - 1, 0, nbins - 1); nxt = s[1:]
    centres = 0.5 * (edges[:-1] + edges[1:]); medians = np.full(nbins, np.nan); counts = np.bincount(idx, minlength=nbins)
    for j in np.flatnonzero(counts >= min_count):
        medians[j] = np.median(nxt[idx == j])
    mask = np.isfinite(medians); nz = np.flatnonzero(mask)
    gap = float(1.0 - nz.size / (nz[-1] - nz[0] + 1)) if nz.size else 1.0
    pieces, start = [], None
    for j in range(nbins + 1):
        if j < nbins and mask[j]:
            start = j if start is None else start
        elif start is not None:
            pieces.append((start, j)); start = None
    count, extrema = 0, []
    for (p, q) in pieces:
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
            kept = pts[1:-1]; pts = [0] + [m for n_, m in enumerate(kept) if (n_ == 0 or np.sign(y[m] - y[pts[n_]]) != 0)] + [y.size - 1]
            changed = True
            while changed and len(pts) > 2:
                changed = False
                for m in range(1, len(pts) - 1):
                    if np.sign(y[pts[m]] - y[pts[m - 1]]) == np.sign(y[pts[m + 1]] - y[pts[m]]):
                        del pts[m]; changed = True; break
        inner = pts[1:-1]; count += len(inner); extrema += [p + m for m in inner]
    return {"count": count, "gap": gap, "n_pieces": len(pieces), "centres": centres, "medians": medians, "mask": mask, "extrema": extrema}


def kind_of(count, gap):
    if count is None:
        return "escaped"
    if gap is not None and gap > GAP_BANDED:
        return "banded"
    return {0: "monotone", 1: "spiral", 2: "screw"}.get(count, "funnel")


def truth_sections(a, c, starts, target=2000, t_max=15000.0, t_discard=500.0, chunk=4000):
    """Both section sequences (x maxima; Barrio's -y) of the target at a batch of points (a_i, c_i) from ``starts`` (k x 3), integrated as
    one batch until every surviving point has ``target`` x maxima (``t_max`` at most) after ``t_discard`` time units."""
    a = np.asarray(a, float); c = np.asarray(c, float); sysm = BatchRossler(a, c); states = np.array(starts, float).reshape(-1, 3); k = states.shape[0]
    xp = x_p2(a, c); xs = [[] for _ in range(k)]; ys = [[] for _ in range(k)]; dead = np.zeros(k, bool)

    def advance(st):
        with np.errstate(all="ignore"):
            st = flow_map(sysm, st, R.DT, R.SUBSTEPS)
        bad = ~np.all(np.isfinite(st), axis=1) | (np.abs(st).max(axis=1) > 1e3)
        if bad.any():
            dead[bad] = True; st[bad] = 0.0
        return st
    for _ in range(int(round(t_discard / R.DT))):
        states = advance(states)
    t = 0.0; buf = np.empty((chunk, k, 3))
    while t < t_max:
        for j in range(chunk):
            states = advance(states); buf[j] = states
        for i in range(k):
            if not dead[i]:
                ser = buf[:, i, :]; xs[i].append(section(ser, 0)[0]); ys[i].append(crossings_minus_y(ser, xp[i]))
        t += chunk * R.DT; have = min((sum(len(v) for v in xs[i]) for i in range(k) if not dead[i]), default=target)
        if have >= target:
            break
    return [np.concatenate(v) if v else np.zeros(0) for v in xs], [np.concatenate(v) if v else np.zeros(0) for v in ys], dead


def loop_sections(loop, start, a, c, steps=250000, discard=10000):
    """Both section sequences of a loop's orbit from ``start`` (a reservoir state): ``steps`` steps, the first ``discard`` dropped."""
    with np.errstate(all="ignore"):
        res = loop.rollout(1.0, np.asarray(start, float)[None, :], steps)
    obs = res["observations"][:, 0, :]
    if res["diverged_at"] >= 0 or not np.all(np.isfinite(obs)) or obs.shape[0] < steps:
        return None, None
    o = obs[discard:]
    return section(o, 0)[0], crossings_minus_y(o, x_p2(a, c))


def section_row(xs, ys):
    """The extrema counts and kinds of both sequences."""
    row = {"n_xmax": int(xs.size), "n_ycross": int(ys.size)}
    for tag, seq in (("x", xs), ("y", ys)):
        r = return_map_extrema(seq); row[f"count_{tag}"] = r["count"]; row[f"gap_{tag}"] = None if r["gap"] is None else round(r["gap"], 3); row[f"kind_{tag}"] = kind_of(r["count"], r["gap"])
    return row
