"""The Lorenz system fully observed (Fig. 1): the conventions of the experiment, its two methods, and the events read off a sweep.

* the target: sigma = 10, beta = 8/3, rho the parameter; the time-dt map of :mod:`rcbif.systems` (DOP853, dt = 0.02, two substeps);
* the records: four orbits from next to the origin, (+-1, +-1, 0) and (+-1, +-1, 10), nothing discarded, warm-up 50 + 500 rows each
  (the departure from the unstable origin and the approach to the attractor; below the chaos the damped spirals onto C+-);
* the reservoir: :func:`rcbif.reservoir.build_reservoir` from the config's hyperparameters (in Fig. 1 a symmetric A_0, N = 300,
  spectral radius 0.1; W_in anchored on the eigenvectors of the three most negative eigenvalues, one per coordinate, column
  norm = the input scale; the control: a random W_in of the same column norm);
* the readout: one least-squares fit over the rows of the four records (each driven from the zero state);
* method 1, the line: the models of two samples rho_A, rho_B mixed as (1 - s) Phi_A + s Phi_B (:class:`rcbif.mixing.Loop`), read at
  rho(s) = rho_A + s (rho_B - rho_A);
* method 2, the gain: the model of one sample with its feedback scaled, s -> tanh((A + eps W_in W_out) s + b)
  (:class:`rcbif.readout.ClosedLoop` at gain eps);
* every point is read by :func:`rcbif.sweep.measure_point` (the section at the maxima of z; the gates of lambda_1(28) = 0.903649;
  the windows of the partial-observation experiment: rollout 6000 steps, the last 4500 read, Lyapunov 4000, up to 16 more windows;
  with ``transient_steps`` the long-transient test of every chaotic attractor, as in Fig. 3), the target by the same procedure on
  its time-dt map (:class:`rcbif.reference_map.ReferenceMap`) from 8 states of its records;
* the fixed points are named by :func:`namer` (the geometric names, with one origin), for the model and the target alike;
* the events of a sweep (:func:`full_events`): where the origin is stable and how it loses stability (:func:`origin_losses`, the
  pitchfork), the Hopf points of C+ and C-, where the rank-1 label first becomes chaotic and first leaves the target, and the flips
  of the side the origin's unstable branch is captured on (the homoclinic explosion).
"""

from __future__ import annotations

import numpy as np

from rcbif import sweep
from rcbif.classify import Thresholds, fixed_point_class
from rcbif.mixing import Loop
from rcbif.readout import ClosedLoop, drive, fit_readout
from rcbif.reference_map import ReferenceMap
from rcbif.systems import Lorenz, integrate
from rcbif.windows import Windows

SIGMA, BETA = 10.0, 8.0 / 3.0
DT, SUBSTEPS = 0.02, 2
STARTS = ((1.0, 1.0, 0.0), (-1.0, -1.0, 0.0), (1.0, 1.0, 10.0), (-1.0, -1.0, 10.0))
RECORD = dict(warm=50, rows=500)
WINDOWS = Windows(rollout_steps=6000, rollout_transient=1500, le_steps=4000, max_extensions=16)
CHANNEL = 2  # the section: maxima of z
LAMBDA1_GATE = 0.903649
RHO_PITCHFORK, RHO_HOM, RHO_ATTR, RHO_HOPF = 1.0, 13.926, 24.06, SIGMA * (SIGMA + BETA + 3.0) / (SIGMA - BETA - 1.0)
N_STARTS = 8


def system(rho):
    return Lorenz(sigma=SIGMA, rho=float(rho), beta=BETA)


def thresholds():
    return Thresholds.for_lambda1(LAMBDA1_GATE)


def records(rho, rec=RECORD, starts=STARTS):
    """One orbit per start, warm-up + rows samples, nothing discarded."""
    return [
        integrate(system(rho), np.asarray(s, float), rec["warm"] + rec["rows"], DT, substeps=SUBSTEPS) for s in starts
    ]


def even_rows(n, k=N_STARTS):
    return np.linspace(0, n - 1, k).astype(int)


def train(res, rho, rec=RECORD, starts=STARTS):
    """The readout at rho: every record driven from the zero state, the first ``warm`` rows washing it out, one least-squares fit over
    the (state, next sample) pairs of all records. Returns W_out, the fit's NRMSE, the training states, the samples they predict and
    what the least-squares solve kept (:func:`rcbif.readout.fit_readout`)."""
    S, T = [], []
    for u in records(rho, rec, starts):
        s, t = drive(res.W_in, res.A, res.b, u, rec["warm"], rec["rows"])
        S.append(s)
        T.append(t)
    S, T = np.vstack(S), np.vstack(T)
    w_out, info = fit_readout(S, T, 0.0)
    fit = float(np.sqrt(np.mean((S @ w_out.T - T) ** 2) / np.mean(np.var(T, axis=0))))
    return w_out, fit, S, T, info


def reach_of(T):
    return float(np.max(np.ptp(T, axis=0)))


def single_loop(res, w_out, S, T):
    """The closed loop of one readout at any gain eps (W_cl(eps) = A + eps W_in W_out)."""
    return ClosedLoop(
        w_res=res.A,
        w_in=res.W_in,
        bias=res.b,
        w_out=np.asarray(w_out, float),
        dt=DT,
        training_states=np.asarray(S, float),
        training_series=np.asarray(T, float),
    )


def equilibria(rho):
    eq = system(rho).equilibria()
    return [v for v in eq.values()]


def namer(reach, origin_fraction=0.02, same=1e-3):
    """The names of the fixed points in Fig. 1: those of :func:`rcbif.classify.fixed_point_class` (the origin, on the z axis, a mirror
    pair, other), except that only the fixed point nearest the origin (and any within ``same`` x reach of it: the same point found
    twice) is the origin. The pair born at the pitchfork stays within the geometric tolerance of the origin (``origin_fraction`` x
    reach) for a while after it and is named by the rest of the rules -- a mirror pair, or 'other' when the model breaks the symmetry."""

    def name(readout, others):
        r = np.asarray(readout, float)
        pts = [r] + [np.asarray(o, float) for o in others]
        nearest = min(pts, key=lambda q: float(np.max(np.abs(q))))
        if float(np.max(np.abs(r))) < origin_fraction * reach and float(np.max(np.abs(r - nearest))) < same * reach:
            return "origin"
        return fixed_point_class(r, reach, others, origin_fraction=0.0)

    return name


def measure_gain(loop, eps, windows=WINDOWS, previous=(), separatrix=None, transient_steps=0):
    """The model of one sample at feedback gain eps, read by the one procedure from 8 of its training states."""
    S = loop.training_states
    out = sweep.measure_point(
        loop,
        float(eps),
        S[even_rows(S.shape[0])],
        windows,
        thresholds(),
        CHANNEL,
        previous_fixed_points=previous,
        keep_tails=1,
        separatrix=separatrix,
        transient_steps=transient_steps,
        namer=namer(loop.reach),
    )
    out["reach"] = float(loop.reach)
    return out


def mixture(res, WA, WB, s, reach, T):
    return Loop(
        res, [WA, WB], [1.0 - s, s], dt=DT, th=thresholds(), reach=reach, le_steps=WINDOWS.le_steps, training_series=T
    )


def measure_line(
    res, WA, WB, rA, rB, rho, starts, reach, T, windows=WINDOWS, previous=(), separatrix=None, transient_steps=0
):
    """The mixture (1 - s) Phi_A + s Phi_B at rho(s) = rho, read by the one procedure from ``starts`` (8 training states of the two)."""
    s = (rho - rA) / (rB - rA)
    loop = mixture(res, WA, WB, s, reach, T)
    out = sweep.measure_point(
        loop,
        1.0,
        starts,
        windows,
        thresholds(),
        CHANNEL,
        previous_fixed_points=previous,
        target_equilibria=equilibria(rho),
        keep_tails=1,
        separatrix=separatrix,
        transient_steps=transient_steps,
        namer=namer(loop.reach),
    )
    out["reach"] = float(loop.reach)
    return out


def measure_truth(rho, rec=RECORD, windows=WINDOWS, separatrix=None, transient_steps=0):
    """The target at rho, read by the one procedure from 8 states of its records."""
    U = np.vstack([u[rec["warm"] :] for u in records(rho, rec)])
    reach = max(reach_of(U), 1e-3)
    ref = ReferenceMap(systems=[system(rho)], weights=[1.0], dt=DT, substeps=SUBSTEPS, reach=reach, training_series=U)
    out = sweep.measure_point(
        ref,
        1.0,
        U[even_rows(U.shape[0])],
        windows,
        thresholds(),
        CHANNEL,
        keep_tails=1,
        separatrix=separatrix,
        transient_steps=transient_steps,
        namer=namer(reach),
    )
    out["reach"] = float(reach)
    return out


def point_row(out, x):
    """One measured point: the rank-1 / rank-2 reading (for a fixed point, its name), the counts, the reach, the fixed points (class,
    stability, the moduli of the three leading multipliers and the leading one itself). Returns the row, the z maxima of the rank-1
    attractor and its tail."""
    p = out["point"]
    fps = []
    for f in out["fixed_points"]:
        mu = np.asarray(f["multipliers"])
        mu = mu[np.argsort(-np.abs(mu))][:3]
        fps.append(
            {
                "class": f["class"],
                "readout": [float(v) for v in np.atleast_1d(f["readout"])],
                "stable": bool(f["stable"]),
                "saturation": float(f["saturation"]),
                "mods": [float(v) for v in np.abs(mu)],
                "pair_mod": float(np.abs(mu[np.abs(mu.imag) > 1e-9][0])) if np.any(np.abs(mu.imag) > 1e-9) else None,
                "mu1": [float(mu[0].real), float(mu[0].imag)],
            }
        )
    row = {
        "x": float(x),
        "label": p["rank1_label"],
        "fixed_point_class": p.get("rank1_fixed_point_class") if p["rank1_label"] == "fixed point" else None,
        "period": p.get("rank1_period"),
        "lambda1": p.get("rank1_lambda1"),
        "lambda2": p.get("rank1_lambda2"),
        "lambda3": p.get("rank1_lambda3"),
        "rank2_label": p.get("rank2_label"),
        "n_attractors": p["n_attractors"],
        "n_starts": p["n_starts"],
        "n_diverged": p["n_diverged"],
        "n_saturated": p["n_saturated"],
        "reach": float(out["reach"]),
        "fixed_points": fps,
    }
    return row, out["stored"].get("section", np.zeros(0)), (out["tails"][0] if out["tails"] else None)


# ------------------------------------------------------------------------------------------------------------- events
PAIR_JUDGED = (
    0.05  # the pair born where the origin loses stability is judged where it first reaches this fraction of the reach,
)
MIRROR_TOL = 0.05  # and is a mirror pair when one member's mirror image (-x, -y, z) lies within this fraction of the pair's size of the other


def follow_pair(rows, k, pair):
    """Follow the two new fixed points of :func:`origin_losses` up the sweep from row ``k`` -- each to the unsaturated fixed point other
    than the origin on its side of x = 0 nearest to where it was -- to the first row where the larger reaches PAIR_JUDGED of the reach
    (just past the loss the pair is small, and a model's fixed small breach of x -> -x looks large beside it), or to the last row it can
    be followed to. Returns that row's x and the pair there."""
    at = rows[k]["x"]
    for j in range(k, len(rows)):
        if j > k:
            nxt = []
            for p in pair:
                c = [
                    np.asarray(q["readout"], float)
                    for q in rows[j]["fixed_points"]
                    if q["class"] != "origin" and q["saturation"] < 0.5 and np.sign(q["readout"][0]) == np.sign(p[0])
                ]
                if not c:
                    return at, pair
                nxt.append(min(c, key=lambda v: float(np.max(np.abs(v - p)))))
            pair, at = nxt, rows[j]["x"]
        if max(float(np.max(np.abs(p))) for p in pair) >= PAIR_JUDGED * float(rows[j]["reach"]):
            break
    return at, pair


def origin_losses(rows, lead):
    """Every grid interval, scanning upward, over which the origin loses stability (its leading multiplier's modulus through 1), and
    how: the leading multiplier at the upper point (real positive, real negative or complex), the interpolated crossing, and the new
    fixed points next to the origin -- at the upper point, the (at most two) unsaturated fixed points other than the origin that lie
    nearer to it than any fixed point other than the origin did at the lower point (distance: the largest coordinate of the
    difference of the readouts), with name, stability and readout. ``kind``: 'pitchfork' -- a real positive multiplier and two new
    fixed points on opposite sides of x = 0 that, followed up the sweep to where the pair reaches PAIR_JUDGED of the reach
    (:func:`follow_pair`; ``judged_at``), are mirror images of each other within MIRROR_TOL of the pair's size (``pair_size``, the
    largest coordinate of either; ``pair_asymmetry``, the largest coordinate of the difference between one and the other's mirror
    image over the pair's size); 'asymmetric pitchfork' -- the same, not mirror images (the model breaks x -> -x); 'real, one-sided'
    -- a real positive multiplier otherwise; 'flip' / 'Hopf' for a real negative / complex one."""

    def others(r, origin):
        o = np.asarray(origin["readout"], float)
        return sorted(
            (
                (float(np.max(np.abs(np.asarray(q["readout"], float) - o))), i, q)
                for i, q in enumerate(r["fixed_points"])
                if q is not origin and q["class"] != "origin" and q["saturation"] < 0.5
            ),
            key=lambda v: v[:2],
        )

    out = []
    for i, (r0, r1) in enumerate(zip(rows[:-1], rows[1:])):
        f0, f1 = lead(r0, "origin"), lead(r1, "origin")
        if not (f0 and f1 and f0["mods"][0] < 1.0 <= f1["mods"][0]):
            continue
        re, im = f1["mu1"]
        m0, m1 = f0["mods"][0], f1["mods"][0]
        mult = "complex" if abs(im) > 1e-9 else ("real positive" if re > 0 else "real negative")
        before = others(r0, f0)
        d0 = before[0][0] if before else np.inf
        new = [q for d, _, q in others(r1, f1) if d < d0][:2]
        sides = sorted(float(np.sign(q["readout"][0])) for q in new)
        judged = {}
        if mult == "complex":
            kind = "Hopf"
        elif mult == "real negative":
            kind = "flip"
        elif len(new) == 2 and sides == [-1.0, 1.0]:
            at, (a, b) = follow_pair(rows, i + 1, [np.asarray(q["readout"], float) for q in new])
            size = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
            asym = float(np.max(np.abs(a - np.array([-b[0], -b[1], b[2]])))) / size
            kind = "pitchfork" if asym < MIRROR_TOL else "asymmetric pitchfork"
            judged = {"judged_at": at, "pair_size": round(size, 4), "pair_asymmetry": round(asym, 4)}
        else:
            kind = "real, one-sided"
        out.append(
            {
                "between": [r0["x"], r1["x"]],
                "x": round(r0["x"] + (1.0 - m0) * (r1["x"] - r0["x"]) / (m1 - m0), 4),
                "multiplier": mult,
                "kind": kind,
                **judged,
                "new_fixed_points": [
                    {"class": q["class"], "stable": q["stable"], "readout": [round(v, 4) for v in q["readout"]]}
                    for q in new
                ],
            }
        )
    return out


def runs_of(xs):
    """Consecutive grid points (the grid's own spacing) as [first, last] runs."""
    if not xs:
        return []
    step = min((b - a for a, b in zip(xs[:-1], xs[1:])), default=0.0)
    out = [[xs[0], xs[0]]]
    for a, b in zip(xs[:-1], xs[1:]):
        if b - a > 1.5 * step:
            out.append([b, b])
        else:
            out[-1][1] = b
    return out


def full_events(rows):
    """The events along the sweep, read off the census and the labels: where the origin is stable and where it loses stability (its
    leading multiplier through 1; how, :func:`origin_losses` -- the pitchfork), where the mirror pair C+- appears and where its complex
    pair crosses the unit circle (Hopf), and where the rank-1 label first becomes chaotic and first leaves the target (diverged /
    saturated), scanning upward; the label and, for a fixed point, the name of the rank-1 attractor at every grid point."""
    ev = {}

    def lead(r, cls):
        f = [q for q in r["fixed_points"] if q["class"] == cls and q["saturation"] < 0.5]
        return f[0] if f else None

    o = [(r["x"], lead(r, "origin")) for r in rows]
    o = [(x, f["mods"][0]) for x, f in o if f]
    ev["origin_unstable"] = next((x1 for (x0, m0), (x1, m1) in zip(o[:-1], o[1:]) if m0 < 1.0 <= m1), None)
    ev["origin_stable"] = runs_of([x for x, m in o if m < 1.0])
    ev["origin_losses"] = origin_losses(rows, lead)
    pf = next((d for d in ev["origin_losses"] if d["kind"] in ("pitchfork", "asymmetric pitchfork")), None)
    ev["pitchfork"] = pf["x"] if pf else None
    ev["pitchfork_asymmetry"] = pf["pair_asymmetry"] if pf else None
    ev["mirror_pair_from"] = next((r["x"] for r in rows if lead(r, "mirror pair")), None)

    def member(r, sign):  # C+ (readout x > 0) or C- (x < 0) of the mirror pair, tracked separately
        f = [
            q
            for q in r["fixed_points"]
            if q["class"] == "mirror pair"
            and q["saturation"] < 0.5
            and q["pair_mod"] is not None
            and sign * q["readout"][0] > 0
        ]
        return (
            min(f, key=lambda q: float(np.linalg.norm(q["readout"]))) if f else None
        )  # the nearest to the origin (not a far, spurious one)

    for name, sign in (("C+", 1.0), ("C-", -1.0)):
        h = [(r["x"], member(r, sign)) for r in rows]
        h = [(x, f["pair_mod"]) for x, f in h if f]
        ev[f"hopf_{name}"] = [
            round(x0 + (1.0 - m0) * (x1 - x0) / (m1 - m0), 4)
            for (x0, m0), (x1, m1) in zip(h[:-1], h[1:])
            if (m0 - 1.0) * (m1 - 1.0) < 0
        ]
    ev["hopf"] = sorted(ev["hopf_C+"] + ev["hopf_C-"])
    ev["chaos_from"] = next((r["x"] for r in rows if r["label"] == "chaotic"), None)
    ev["leaves_from"] = next(
        (
            r["x"]
            for r in rows
            if r["label"] in ("diverged", "saturated")
            and r["x"] > (ev["chaos_from"] if ev["chaos_from"] is not None else -1e9)
        ),
        None,
    )
    # between which grid points the origin's unstable branch starts to be captured on the other side: read within each stretch of the
    # separatrix method's domain (the model's own C+- both stable), never across a grid point outside it, so that a pair that is stable
    # again above the chaos is not compared with the pair below it
    flips, last = [], None  # last: (x, side) of the latest captured branch in the current stretch
    for r in rows:
        b = {q["branch"]: q for q in r.get("separatrix", [])}.get("+")
        if b is None or not b.get("applies"):
            last = None
            continue
        side = b.get("captured_same_side")
        if side not in (
            "same",
            "opposite",
        ):  # in the domain but not captured (a long transient, or the bistable window)
            continue
        if last is not None and last[1] != side:
            flips.append([last[0], r["x"]])
        last = (r["x"], side)
    ev["homoclinic"] = flips
    ev["labels"] = [[r["x"], r["label"]] for r in rows]
    ev["fixed_point_class"] = [[r["x"], r["fixed_point_class"]] for r in rows if r["label"] == "fixed point"]
    return ev
