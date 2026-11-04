"""The Rossler (a, c) plane (b = 0.2), fully observed: the conventions of the plane experiment, its records, and the measurement
of one point -- for the target (its time-dt map) and for a closed loop -- by the one procedure of the repository.

* the target: dx/dt = -y - z, dy/dt = x + a y, dz/dt = b + z (x - c), b = 0.2; the time-dt map of :mod:`rcbif.systems`
  (DOP853, dt = 0.05, two substeps) produces every series; the record starts next to the origin at (0.5, 0, 0) and nothing is
  discarded (it holds the departure from the inner equilibrium and the arrival on the attractor): warm-up 100 rows, 6000
  training rows, 6000 check rows;
* the equilibria P1 (outer, x near c) and P2 (inner, the one the attractor winds around);
* the classifier's gates scale with the constant ``LAMBDA1_GATE`` = 0.071589, the target's lambda_1 at the textbook point
  (0.2, 5.7) by the repository's Lyapunov routine; the section is at the maxima of x;
* the windows: rollout 15231 steps (the last 7615 read), Lyapunov 20309 steps -- 27 and 72 Lyapunov times for the transient and
  the exponents, as for Lorenz; the tail read is 27 Lyapunov times (at least about 24 revolutions of 5.9 time units); an orbit that
  has not settled is followed for up to 3 more windows (2284 time units, about the budget of the Lorenz experiments, 1920);
* one point is measured by :func:`rcbif.sweep.measure_point` from 8 training starts (evenly spaced over the training rows: the
  target's states, or the loop's reservoir states) -- the target through :class:`rcbif.reference_map.ReferenceMap`, the loop
  through :class:`rcbif.mixing.Loop`; the label is the rank-1 attractor's.
"""

from __future__ import annotations

import numpy as np

from rcbif import sweep
from rcbif.classify import Thresholds
from rcbif.mixing import Loop
from rcbif.preshape import drive_series
from rcbif.readout import fit_readout
from rcbif.reference_map import ReferenceMap
from rcbif.systems import Rossler, integrate
from rcbif.windows import Windows

B = 0.2
DT = 0.05
SUBSTEPS = 2
START = (0.5, 0.0, 0.0)
RECORD = dict(warm=100, rows=6000, check=6000)
WINDOWS = Windows(rollout_steps=15231, rollout_transient=7616, le_steps=20309, max_extensions=3)   # an unsettled orbit is followed for up to 3 more windows (2284 tu; Lorenz: 16 x 120 = 1920 tu)
CHANNEL = 0                                       # the section: maxima of x
LAMBDA1_GATE = 0.071589                           # the target's lambda_1 at (a, c) = (0.2, 5.7), dt 0.05
TEXTBOOK = (0.2, 5.7)
N_STARTS = 8


def system(a, c):
    return Rossler(a=float(a), b=B, c=float(c))


def thresholds():
    return Thresholds.for_lambda1(LAMBDA1_GATE)


def equilibria(a, c):
    """(P1, P2): the outer and the inner equilibrium (None when the saddle-node c^2 = 4ab has not happened)."""
    eq = system(a, c).equilibria()
    return (eq.get("outer"), eq.get("inner"))


def namer(a, c, reach):
    """Names a fixed point of a model of the point (a, c) by the target's equilibrium it stands for: 'P2' (inner), 'P1' (outer),
    or 'other' (farther than 5 % of the reach from both)."""
    p1, p2 = equilibria(a, c)

    def name(readout, others):
        r = np.asarray(readout, float)
        for nm, p in (("P2", p2), ("P1", p1)):
            if p is not None and float(np.linalg.norm(r - p)) < 0.05 * reach:
                return nm
        return "other"
    return name


def record(a, c, rec=RECORD):
    """The series from START (nothing discarded): warm-up + training + check rows; None when it leaves (not finite or |u| > 1e3)."""
    u = integrate(system(a, c), START, rec["warm"] + rec["rows"] + rec["check"], DT, substeps=SUBSTEPS)
    return u if np.all(np.isfinite(u)) and float(np.max(np.abs(u))) < 1e3 else None


def reach_of(series):
    """The largest per-coordinate extent of the training rows: the scale of the fitted attractor (the divergence rule's unit)."""
    return float(np.max(np.ptp(series, axis=0)))


def even_rows(n_rows, n=N_STARTS):
    return np.linspace(0, n_rows - 1, n).astype(int)


def measure_truth(a, c, u, rec=RECORD, windows=WINDOWS):
    """The target at (a, c), read by the one procedure from 8 states of its own record (the training rows)."""
    w, n = rec["warm"], rec["rows"]; train = u[w: w + n]; reach = reach_of(train)
    ref = ReferenceMap(systems=[system(a, c)], weights=[1.0], dt=DT, substeps=SUBSTEPS, reach=reach, training_series=train)
    out = sweep.measure_point(ref, 1.0, train[even_rows(n)], windows, thresholds(), CHANNEL, namer=namer(a, c, reach))
    return summarise(out)


def summarise(out):
    """The numbers of one measured point that the tables keep."""
    p, atts = out["point"], out["attractors"]
    return {"label": p["rank1_label"], "period": p.get("rank1_period"), "lambda1": p.get("rank1_lambda1"), "lambda2": p.get("rank1_lambda2"),
            "lambda3": p.get("rank1_lambda3"), "n_attractors": p["n_attractors"], "n_diverged": p["n_diverged"], "n_saturated": p["n_saturated"],
            "rank2_label": p.get("rank2_label"), "attractors": [{"label": x["label"], "lambda1": x.get("lambda1"), "period": x.get("period"),
                                                                  "n_orbits": x.get("n_orbits"), "started_from": x.get("started_from")} for x in atts],
            "fixed_points": [{"class": f["class"], "readout": [float(v) for v in np.atleast_1d(f["readout"])], "stable": bool(f["stable"]),
                              "multipliers": [[float(m.real), float(m.imag)] for m in np.asarray(f["multipliers"])[np.argsort(-np.abs(np.asarray(f["multipliers"])))][:3]]}
                             for f in out["fixed_points"]]}


def train_single(res, a, c, u, rec=RECORD):
    """One readout at (a, c) from its record: teacher forcing from the zero state, the first ``warm`` rows wash it out, the next
    ``rows`` (state, next sample) pairs are fitted by least squares (no ridge, no intercept). Returns W_out, the fit's NRMSE,
    the reservoir states of every row after the warm-up (training and check), and the record's rows they predict."""
    w, n = rec["warm"], rec["rows"]
    S = drive_series(res, u)[w: -1]; T = u[w:]                      # S[k] has seen u_0 .. u_{w+k-1} and predicts u_{w+k}
    w_out = fit_readout(S[:n], T[:n], 0.0)
    fit = float(np.sqrt(np.mean((S[:n] @ w_out.T - T[:n]) ** 2) / np.mean(np.var(T[:n], axis=0))))
    return w_out, fit, S, T


def single_loop(res, w_out, train_series, reach, windows=WINDOWS):
    return Loop(res, [w_out], dt=DT, th=thresholds(), reach=reach, le_steps=windows.le_steps, training_series=train_series)


def valid_time(loop, state, truth):
    """The closed loop from ``state`` against ``truth`` (rows x 3): the first step at which the error, normalised by the truth's
    variance (summed over the coordinates), exceeds 0.5; in steps and Lyapunov times of LAMBDA1_GATE."""
    truth = np.asarray(truth, float); var = float(np.sum(np.var(truth, axis=0)))
    obs = loop.rollout(1.0, np.asarray(state, float)[None, :], truth.shape[0])["observations"][:, 0, :]
    m = obs.shape[0]; err = np.sqrt(np.sum((obs - truth[:m]) ** 2, axis=1) / var)
    bad = np.flatnonzero(~(err <= 0.5)); k = int(bad[0]) if bad.size else m
    return {"vpt_steps": k, "vpt_lyapunov_times": k * DT * LAMBDA1_GATE, "capped": bool(not bad.size)}


def operating_point(res, u, S, rows):
    """How hard the inputs drive the reservoir over the training rows: |W_in u| per unit and |s| (median, 90 %), the fraction of
    units beyond 0.9 (tanh's rails)."""
    drive = np.abs(u[:rows] @ res.w_in.T); s = np.abs(S[:rows])
    return {"input_median": float(np.median(drive)), "input_p90": float(np.percentile(drive, 90)), "state_median": float(np.median(s)),
            "state_p90": float(np.percentile(s, 90)), "saturated_fraction": float(np.mean(s > 0.9))}


def measure_single(res, a, c, u, rec=RECORD, windows=WINDOWS):
    """One single model at (a, c): training, its operating point, the valid time from the end of training over the check rows, and
    the closed loop read by the one procedure from 8 of its training states."""
    w, n = rec["warm"], rec["rows"]
    w_out, fit, S, T = train_single(res, a, c, u, rec); reach = reach_of(T[:n])
    loop = single_loop(res, w_out, T[:n], reach, windows)
    vpt = valid_time(loop, S[n], T[n:])
    out = sweep.measure_point(loop, 1.0, S[:n][even_rows(n)], windows, thresholds(), CHANNEL, target_equilibria=[p for p in equilibria(a, c) if p is not None],
                              namer=namer(a, c, reach))
    row = {"a": float(a), "c": float(c), "fit": fit, "reach": reach, **vpt, **operating_point(res, u[w:], S, n), **summarise(out)}
    return row, w_out


# ------------------------------------------------------------------------------------------------ the circle through a triangle
def circumcircle_points(triangle, n=16):
    """``n`` points evenly spaced on the circle through the triangle's vertices, drawn in the coordinates normalised by the
    triangle's own extents (a / (a_max - a_min), c / (c_max - c_min)), starting at the first vertex. Returns (points (n x 2) in
    (a, c), the angle of each point, the index of the vertex each point is (or -1), the centre in (a, c), the radius in the
    normalised coordinates). In those coordinates a right isosceles triangle has its vertices 90 degrees apart, so with n a
    multiple of 4 every vertex is one of the points."""
    tri = np.asarray(triangle, float); lo = tri.min(axis=0); scale = np.ptp(tri, axis=0); z = (tri - lo) / scale
    A, Bv, C = z; d = 2.0 * (A[0] * (Bv[1] - C[1]) + Bv[0] * (C[1] - A[1]) + C[0] * (A[1] - Bv[1]))
    ux = ((A @ A) * (Bv[1] - C[1]) + (Bv @ Bv) * (C[1] - A[1]) + (C @ C) * (A[1] - Bv[1])) / d
    uy = ((A @ A) * (C[0] - Bv[0]) + (Bv @ Bv) * (A[0] - C[0]) + (C @ C) * (Bv[0] - A[0])) / d
    cen = np.array([ux, uy]); r = float(np.linalg.norm(A - cen)); th0 = float(np.arctan2(A[1] - cen[1], A[0] - cen[0]))
    th = th0 + 2.0 * np.pi * np.arange(n) / n; pts = (cen + r * np.c_[np.cos(th), np.sin(th)]) * scale + lo
    vertex = [next((k for k, v in enumerate(tri) if np.allclose(p, v, atol=1e-9)), -1) for p in pts]
    for k, v in enumerate(vertex):                     # the vertices exactly (no round-off)
        if v >= 0:
            pts[k] = tri[v]
    return pts, th, vertex, cen * scale + lo, r


# --------------------------------------------------------------------------------------------- the LIP test (Bagarinao 1999a)
def probe_points(u, res, rec=RECORD, every=30):
    """Evaluation points from one record: every ``every``-th training row -- the reservoir state there (machine-independent: the
    reservoir is shared) and the record sample that state has just consumed (the target map's input)."""
    w, n = rec["warm"], rec["rows"]; idx = np.arange(1, n, every)
    S = drive_series(res, u)[w: -1]
    return S[idx], u[w + idx - 1]


def spectrum(F):
    """Singular values of the predictor family evaluated at common points (rows: predictors), centred over the predictors, divided
    by the largest: the principal components of the pairwise differences g_i - g_j (Bagarinao et al. 1999a, Sec. 4)."""
    Fc = np.asarray(F, float) - np.mean(F, axis=0); s = np.linalg.svd(Fc, compute_uv=False)
    return s / s[0] if s[0] > 0 else s


def lip_test(W, S, U, systems, subsets=20, subset_size=None, seed=0, n_report=8):
    """The LIP test of a family of single models: the readouts ``W`` (K, 3, N) evaluated at the common reservoir states ``S`` (P, N),
    and the target maps of the same K points (``systems``) at the record samples ``U`` (P, 3) the states have just consumed.
    Spectra for every output component and for all three together (each component divided by the target's spread of that
    component over the evaluation points, so that no component dominates by its scale), for the RC and for the target, on the
    whole family and on random subsets of it (Bagarinao's consistency check)."""
    from rcbif.systems import flow_map
    K = len(W); F_rc = np.stack([S @ np.asarray(Wk).T for Wk in W]); F_t = np.stack([flow_map(sy, U, DT, SUBSTEPS) for sy in systems])   # (K, P, 3)
    scale = np.std(U, axis=0); out = {"n_predictors": K, "n_points": int(S.shape[0]), "component_scale": scale.tolist()}
    views = {"x": [0], "y": [1], "z": [2], "all": [0, 1, 2]}
    rng = np.random.default_rng(seed); m = subset_size or max(4, K // 2); subs = [np.sort(rng.choice(K, m, replace=False)) for _ in range(subsets)]
    for name, cols in views.items():
        fr = (F_rc[:, :, cols] / scale[cols]).reshape(K, -1); ft = (F_t[:, :, cols] / scale[cols]).reshape(K, -1)
        out[name] = {"rc": spectrum(fr)[:n_report].tolist(), "target": spectrum(ft)[:n_report].tolist(),
                     "rc_subsets": [spectrum(fr[k])[:n_report].tolist() for k in subs], "target_subsets": [spectrum(ft[k])[:n_report].tolist() for k in subs]}
    out["subsets"] = [k.tolist() for k in subs]
    return out
