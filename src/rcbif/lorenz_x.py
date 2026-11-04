"""The Lorenz system observed through x alone: the conventions of the partial-observation experiment.

Everything here is a convention or a measurement on the TARGET side, or a reading of an x series:

* the target: sigma = 10, beta = 8/3, rho the parameter; the time-dt map of :mod:`rcbif.systems` (DOP853, dt = 0.02, two
  substeps) produces every time series; the attractor record starts from (1, 1, 1) after 400 time units, the fixed-point
  regime is recorded from the mirror pair (+-1, +-1, 1) with nothing discarded;
* the target's Lyapunov exponents: :func:`rcbif.analysis.lyapunov_spectrum` on the reference map (Benettin QR along the
  time-dt map, central-difference Jacobian), the one routine the closed loop is measured with as well;
* the gates of the orbit classifier scale with the target's lambda_1 at rho = 28 (:func:`lambda1_gate`), measured by that
  routine from the end of the rho = 28 record over 1000 time units;
* the reading of one rollout tail of a closed loop (:func:`label_tail`): diverged / saturated / fixed point (with the settling
  rule) / the classifier's label on the maxima of x (chaotic, period-k, torus, unresolved);
* the return map of the |x| maxima (:func:`xmax_series`) and its distance from the target's (:func:`tent_distance`), and the
  prediction checks (:func:`vpt_in_sample`, :func:`vpt_starts`).
"""

from __future__ import annotations

import numpy as np

from rcbif import analysis
from rcbif.classify import Thresholds, classify_orbit
from rcbif.reference_map import ReferenceMap
from rcbif.systems import Lorenz, integrate
from rcbif.windows import Windows

SIGMA, BETA = 10.0, 8.0 / 3.0
DT = 0.02                                                             # the sampling interval
SUBSTEPS = 2                                                          # fixed DOP853 steps per dt
IC = (1.0, 1.0, 1.0)                                                  # the attractor record's start ...
TRANSIENT = 400.0                                                     # ... after this many time units
WARM_ATTR, WARM_TRANS, ROWS, CHECK = 1000, 100, 2000, 3000            # warm-ups (attractor / transient), training rows, check rows
WINDOWS = Windows(rollout_steps=6000, rollout_transient=1500, le_steps=4000, max_extensions=16)   # 120 / 30 / 80 time units; an unsettled orbit is followed for up to 16 more windows (1920 tu)
CHANNEL = 0                                                           # the section coordinate of the classifier: maxima of x
RHO_HOPF = SIGMA * (SIGMA + BETA + 3.0) / (SIGMA - BETA - 1.0)        # 24.7368: the subcritical Hopf bifurcation of C+-
RHO_ATTR = 24.06                                                      # the chaotic attractor exists above this (end of chaos, going down)
RHO_HOM = 13.926                                                      # the homoclinic explosion
RHO_PITCHFORK = 1.0                                                   # the origin loses stability, C+- are born
GATE_RHO = 28.0                                                       # the classifier's gates scale with the target's lambda_1 here
LAMBDA1_GATE = 0.903649                                               # the target's lambda_1 at rho = 28 (dt 0.02): the one constant the gates use (scripts/check_gates.py recomputes it)
RHOS_LINE = [5, 8, 10, 12, 13, 14, 15, 16, 18, 20, 21, 22, 23, 23.5, 24, 24.5, 25, 26, 27, 28, 29, 30, 31, 32, 34, 36, 38, 40]


# ----------------------------------------------------------------------------------------------------------- the target
def lorenz(rho):
    return Lorenz(sigma=SIGMA, rho=float(rho), beta=BETA)


def jac(u, rho):
    x, y, z = u
    return np.array([[-SIGMA, SIGMA, 0.0], [rho - z, -1.0, -x], [y, x, -BETA]])


def c_pm(rho):
    """(C+, C-) of the Lorenz system (both the origin when rho <= 1)."""
    c = np.sqrt(BETA * (rho - 1.0)) if rho > 1.0 else 0.0
    return np.array([c, c, rho - 1.0]), np.array([-c, -c, rho - 1.0])


def equilibrium_xs(rho):
    """The x coordinates of C+, C- and the origin: what a loop observing x alone can be seeded with."""
    cp, cm = c_pm(rho)
    return [float(cp[0]), float(cm[0]), 0.0]


def eq_multipliers(rho, which="C+"):
    """e^{dt J} at an equilibrium: the multipliers of the time-dt map there."""
    u = np.zeros(3) if which == "origin" else (c_pm(rho)[0] if which == "C+" else c_pm(rho)[1])
    return np.exp(DT * np.linalg.eigvals(jac(u, rho)))


def trajectory(rho, ic, n, transient=0.0):
    """n samples dt apart of the orbit from ic after discarding ``transient`` time units (the one map of the repository)."""
    return integrate(lorenz(rho), np.asarray(ic, float), int(n), DT, transient=float(transient), substeps=SUBSTEPS)


def attractor_record(rho, n):
    return trajectory(rho, IC, n, transient=TRANSIENT)


def mirror_pair_ics():
    return np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0]])


def box_ics(n, seed=0, box=((-15.0, 15.0), (-20.0, 20.0), (5.0, 40.0))):
    """n initial points in mirror pairs (x, y, z) / (-x, -y, z), uniform in a box around the rho = 28 attractor (test transients)."""
    rng = np.random.default_rng(1000 + int(seed)); out = []
    for _ in range(n // 2):
        p = [rng.uniform(lo, hi) for lo, hi in box]; out += [p, [-p[0], -p[1], p[2]]]
    return np.array(out, float)


def attractor_regime(rho):
    """True when the orbit from IC (after the transient) has not settled on C+-: the record is the attractor."""
    if rho < RHO_ATTR:
        return False
    probe = attractor_record(rho, 2000)
    return bool(np.ptp(probe[-1000:, 0]) >= 1e-2)


def true_lyapunov(rho, u0, total_tu=1000.0, reach=40.0):
    """The target's Lyapunov exponents per time unit from u0 over ``total_tu`` time units (the repository's one routine:
    Benettin QR along the time-dt map, central-difference Jacobian, the first 200 steps left out)."""
    ref = ReferenceMap(systems=[lorenz(rho)], weights=[1.0], dt=DT, substeps=SUBSTEPS, reach=reach)
    le = analysis.lyapunov_spectrum(ref, 1.0, np.asarray(u0, float), count=3, steps=int(round(total_tu / DT)))
    return [float(v) for v in le["per_time"]]


def lambda1_gate(total_tu=1000.0):
    """The constant the classifier's gates scale with (``LAMBDA1_GATE``; the same number for every experiment)."""
    return LAMBDA1_GATE


def measure_lambda1_gate(total_tu=1000.0):
    """Recompute the gate: the target's lambda_1 at rho = 28 from the end of the rho = 28 record (transient 400 tu, warm-up +
    training + check rows) over ``total_tu`` time units, by the repository's routine."""
    rec = attractor_record(GATE_RHO, WARM_ATTR + ROWS + CHECK)
    return true_lyapunov(GATE_RHO, rec[-1], total_tu=total_tu)[0]


def thresholds(lambda1):
    """The classifier's constants for a target whose leading exponent is ``lambda1`` (a floor keeps the gates positive)."""
    return Thresholds.for_lambda1(max(float(lambda1), 1e-3))


# ------------------------------------------------------------------------------------------------ readings of an x series
def xmax_series(x):
    """Maxima of |x| (the return-map coordinate of the x-only problem; the target's map is a one-valued tent)."""
    z = np.abs(np.asarray(x, float).ravel()); i = np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:])) + 1
    return z[i]


def tent_distance(zl, zt, nbins=32):
    """Distance between two return maps (binned medians of z_{n+1} over the target's z_n range): mean |difference| / range,
    and the fraction of the target's bins the loop covers."""
    if zl.size < 10 or zt.size < 10:
        return float("nan"), 0.0
    lo, hi = float(zt.min()), float(zt.max()); edges = np.linspace(lo, hi, nbins + 1); d, cov, n = [], 0, 0
    for i in range(nbins):
        mt = (zt[:-1] >= edges[i]) & (zt[:-1] < edges[i + 1]); ml = (zl[:-1] >= edges[i]) & (zl[:-1] < edges[i + 1])
        if mt.sum() >= 3:
            n += 1
            if ml.sum() >= 3:
                cov += 1; d.append(abs(np.median(zl[1:][ml]) - np.median(zt[1:][mt])))
    return (float(np.mean(d) / (hi - lo)) if d else float("nan")), (cov / n if n else 0.0)


def which_equilibrium(x, rho, tol_rel=0.05):
    """The equilibrium a physical x sits at: 'C+', 'C-', 'origin' or 'other' (x alone: C+- by x = +-sqrt(beta (rho - 1)))."""
    cp, cm = c_pm(rho); x = float(np.atleast_1d(x)[0]); scale = max(1.0, abs(cp[0]), abs(cp[2]))
    for name, e in (("C+", cp), ("C-", cm), ("origin", np.zeros(3))):
        if abs(x - e[0]) < tol_rel * scale:
            return name
    return "other"


def label_tail(loop, tail, final_state, exponents=None):
    """The reading of one rollout tail (physical x, 1-D): 'diverged' / 'saturated' / 'fixed point' / the classifier's label
    (chaotic, period-k, torus, unresolved). ``exponents``: the loop's Lyapunov exponents along the orbit (computed here if None)."""
    tail = np.asarray(tail, float).ravel(); th = loop.th
    if not np.all(np.isfinite(tail)) or np.any(loop.escaped(tail)):
        return {"label": "diverged"}
    if analysis.state_saturation(final_state) > th.saturation:
        return {"label": "saturated"}
    amplitude = float(np.ptp(tail))
    if amplitude < th.point_fraction * loop.reach:
        return {"label": "fixed point"}
    # the settling rule (without the extension windows): a tail that is small or still shrinking, with a stable fixed point that
    # Newton reaches from its end state within the tail's amplitude, is settling onto that fixed point
    half = tail.size // 2; decay = float(np.ptp(tail[half:]) / np.ptp(tail[:half])) if np.ptp(tail[:half]) > 1e-14 else 1.0
    if amplitude < th.settling_fraction * loop.reach or decay < th.settled_decay:
        s, ok, _ = loop.newton(final_state)
        if ok:
            mu = loop.multipliers(s); x_fp = float((s @ loop.w_outT)[0])
            if np.max(np.abs(mu)) < 1.0 and abs(x_fp - tail[-1]) <= amplitude:
                return {"label": "fixed point", "settling": True, "decay": decay}
    lam = loop.lyapunov(final_state) if exponents is None else list(exponents)
    rec = classify_orbit(tail[:, None], lam, loop.reach, th, CHANNEL); rec["exponents"] = lam
    return rec


def vpt_in_sample(loop, S0, truth, lambda1):
    """The reproduction check: the loop from the first training state against the record from the first training row on
    (NRMSE > 0.5, the variance of the record); in steps, time units and Lyapunov times."""
    truth = np.asarray(truth, float).ravel(); outs, _, _ = loop.rollout_escaping(np.asarray(S0, float)[None, :], truth.size)
    pred = outs[:, 0]; var = float(np.var(truth)); nrmse = np.sqrt((pred - truth) ** 2 / var)
    crossed = np.flatnonzero(~(nrmse <= 0.5)); k = int(crossed[0]) if crossed.size else truth.size
    return {"vpt_steps": k, "vpt_time_units": k * DT, "vpt_lyapunov_times": k * DT * lambda1, "capped": bool(not crossed.size)}


def vpt_starts(loop, states, truth, starts, max_steps, lt_steps):
    """The valid prediction time from states[start] against truth[start:], per start, in Lyapunov times (NRMSE > 0.5)."""
    truth = np.asarray(truth, float).ravel(); var = float(np.var(truth)); var = var if var > 1e-12 else 1.0
    S = states[starts].copy(); h = np.full(len(starts), np.nan); act = np.ones(len(starts), bool); n = int(min(max_steps, truth.size - np.max(starts)))
    with np.errstate(all="ignore"):
        for k in range(n):
            o = (S @ loop.w_outT)[:, 0]; e = np.sqrt((truth[starts + k] - o) ** 2 / var)
            bad = act & ~(e <= 0.5); h[bad] = (k + 1) / lt_steps; act &= ~bad
            if not act.any():
                break
            S = loop.apply(S)
    h[np.isnan(h)] = n / lt_steps
    return float(np.mean(h)), float(np.min(h)), h
