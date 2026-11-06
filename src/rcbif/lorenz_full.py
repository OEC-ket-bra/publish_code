"""The Lorenz system fully observed: the conventions of the full-observation experiment (Fig. 1) and its two methods.

* the target: sigma = 10, beta = 8/3, rho the parameter; the time-dt map of :mod:`rcbif.systems` (DOP853, dt = 0.02, two substeps);
* the records: four orbits from next to the origin, (+-1, +-1, 0) and (+-1, +-1, 10), nothing discarded, warm-up 50 + 500 rows each
  (the departure from the unstable origin and the approach to the attractor; below the chaos the damped spirals onto C+-);
* the reservoir: the common one (:func:`rcbif.preshape.build_symmetric`: symmetric A_0, N = 300, the spectral radius of the config
  (0.1 in Fig. 1); W_in on the three eigenvectors of the most negative eigenvalues, one per coordinate, column norm = the input
  strength; the control: a random W_in of the same column norm);
* the readout: one least-squares fit over the rows of the four records (each driven from the zero state);
* method 1, the line: the models of two samples rho_A, rho_B mixed as (1 - s) Phi_A + s Phi_B (:class:`rcbif.mixing.Loop`), read at
  rho(s) = rho_A + s (rho_B - rho_A);
* method 2, the gain: the model of one sample with its feedback scaled, s -> tanh((A + eps W_in W_out) s + b)
  (:class:`rcbif.readout.ClosedLoop` at gain eps);
* every point is read by :func:`rcbif.sweep.measure_point` (the section at the maxima of z; the gates of lambda_1(28) = 0.903649;
  the windows of the partial-observation experiment: rollout 6000 steps, the last 4500 read, Lyapunov 4000, up to 16 more windows;
  with ``transient_steps`` the long-transient test of every chaotic attractor, as in the partial-observation line), the target by
  the same procedure on its time-dt map (:class:`rcbif.reference_map.ReferenceMap`) from 8 states of its records;
* the fixed points are named by :func:`namer` (the geometric names, with one origin), for the model and the target alike.
"""

from __future__ import annotations

import numpy as np

from rcbif import sweep
from rcbif.classify import Thresholds, fixed_point_class, section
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
CHANNEL = 2                                     # the section: maxima of z
LAMBDA1_GATE = 0.903649
RHO_PITCHFORK, RHO_HOM, RHO_ATTR, RHO_HOPF = 1.0, 13.926, 24.06, SIGMA * (SIGMA + BETA + 3.0) / (SIGMA - BETA - 1.0)
N_STARTS = 8


def system(rho):
    return Lorenz(sigma=SIGMA, rho=float(rho), beta=BETA)


def thresholds():
    return Thresholds.for_lambda1(LAMBDA1_GATE)


def records(rho, rec=RECORD, starts=STARTS):
    """One orbit per start, warm-up + rows samples, nothing discarded."""
    return [integrate(system(rho), np.asarray(s, float), rec["warm"] + rec["rows"], DT, substeps=SUBSTEPS) for s in starts]


def even_rows(n, k=N_STARTS):
    return np.linspace(0, n - 1, k).astype(int)


def train(res, rho, rec=RECORD, starts=STARTS):
    """The readout at rho: every record driven from the zero state, the first ``warm`` rows washing it out, one least-squares fit over
    the (state, next sample) pairs of all records. Returns W_out, the fit's NRMSE, the training states and the samples they predict."""
    S, T = [], []
    for u in records(rho, rec, starts):
        s, t = drive(res.w_in, res.a, res.b, u, rec["warm"], rec["rows"]); S.append(s); T.append(t)
    S, T = np.vstack(S), np.vstack(T); w_out = fit_readout(S, T, 0.0)
    fit = float(np.sqrt(np.mean((S @ w_out.T - T) ** 2) / np.mean(np.var(T, axis=0))))
    return w_out, fit, S, T


def reach_of(T):
    return float(np.max(np.ptp(T, axis=0)))


def single_loop(res, w_out, S, T):
    """The closed loop of one readout at any gain eps (W_cl(eps) = A + eps W_in W_out)."""
    return ClosedLoop(w_res=res.a, w_in=res.w_in, bias=res.b, w_out=np.asarray(w_out, float), dt=DT, training_states=np.asarray(S, float),
                      training_series=np.asarray(T, float), gain=res.gain, input_kind="symmetric")


def equilibria(rho):
    eq = system(rho).equilibria(); return [v for v in eq.values()]


def namer(reach, origin_fraction=0.02, same=1e-3):
    """The names of the fixed points in Fig. 1: those of :func:`rcbif.classify.fixed_point_class` (the origin, on the z axis, a mirror
    pair, other), except that only the fixed point nearest the origin (and any within ``same`` x reach of it: the same point found
    twice) is the origin. The pair born at the pitchfork stays within the geometric tolerance of the origin (``origin_fraction`` x
    reach) for a while after it and is named by the rest of the rules -- a mirror pair, or 'other' when the model breaks the symmetry."""
    def name(readout, others):
        r = np.asarray(readout, float); pts = [r] + [np.asarray(o, float) for o in others]
        nearest = min(pts, key=lambda q: float(np.max(np.abs(q))))
        if float(np.max(np.abs(r))) < origin_fraction * reach and float(np.max(np.abs(r - nearest))) < same * reach:
            return "origin"
        return fixed_point_class(r, reach, others, origin_fraction=0.0)
    return name


def measure_gain(loop, eps, windows=WINDOWS, previous=(), separatrix=None, transient_steps=0):
    """The model of one sample at feedback gain eps, read by the one procedure from 8 of its training states."""
    S = loop.training_states
    out = sweep.measure_point(loop, float(eps), S[even_rows(S.shape[0])], windows, thresholds(), CHANNEL, previous_fixed_points=previous, keep_tails=1,
                              separatrix=separatrix, transient_steps=transient_steps, namer=namer(loop.reach))
    out["reach"] = float(loop.reach); return out


def mixture(res, WA, WB, s, reach, T):
    return Loop(res, [WA, WB], [1.0 - s, s], dt=DT, th=thresholds(), reach=reach, le_steps=WINDOWS.le_steps, training_series=T)


def measure_line(res, WA, WB, rA, rB, rho, starts, reach, T, windows=WINDOWS, previous=(), separatrix=None, transient_steps=0):
    """The mixture (1 - s) Phi_A + s Phi_B at rho(s) = rho, read by the one procedure from ``starts`` (8 training states of the two)."""
    s = (rho - rA) / (rB - rA); loop = mixture(res, WA, WB, s, reach, T)
    out = sweep.measure_point(loop, 1.0, starts, windows, thresholds(), CHANNEL, previous_fixed_points=previous, target_equilibria=equilibria(rho), keep_tails=1,
                              separatrix=separatrix, transient_steps=transient_steps, namer=namer(loop.reach))
    out["reach"] = float(loop.reach); return out


def measure_truth(rho, rec=RECORD, windows=WINDOWS, separatrix=None, transient_steps=0):
    """The target at rho, read by the one procedure from 8 states of its records."""
    U = np.vstack([u[rec["warm"]:] for u in records(rho, rec)]); reach = max(reach_of(U), 1e-3)
    ref = ReferenceMap(systems=[system(rho)], weights=[1.0], dt=DT, substeps=SUBSTEPS, reach=reach, training_series=U)
    out = sweep.measure_point(ref, 1.0, U[even_rows(U.shape[0])], windows, thresholds(), CHANNEL, keep_tails=1, separatrix=separatrix,
                              transient_steps=transient_steps, namer=namer(reach))
    out["reach"] = float(reach); return out


def point_row(out, x):
    """One measured point: the rank-1 / rank-2 reading (for a fixed point, its name), the counts, the reach, the fixed points (class,
    stability, the moduli of the three leading multipliers and the leading one itself), the transient chaos (lifetimes, where its orbits went). Returns the row, the z maxima of the rank-1 attractor, its tail and the z
    maxima of the transient chaos (empty when there is none)."""
    p = out["point"]; fps = []
    for f in out["fixed_points"]:
        mu = np.asarray(f["multipliers"]); mu = mu[np.argsort(-np.abs(mu))][:3]
        fps.append({"class": f["class"], "readout": [float(v) for v in np.atleast_1d(f["readout"])], "stable": bool(f["stable"]), "saturation": float(f["saturation"]),
                    "mods": [float(v) for v in np.abs(mu)], "pair_mod": float(np.abs(mu[np.abs(mu.imag) > 1e-9][0])) if np.any(np.abs(mu.imag) > 1e-9) else None,
                    "mu1": [float(mu[0].real), float(mu[0].imag)]})
    row = {"x": float(x), "label": p["rank1_label"], "fixed_point_class": p.get("rank1_fixed_point_class") if p["rank1_label"] == "fixed point" else None, "period": p.get("rank1_period"), "lambda1": p.get("rank1_lambda1"), "lambda2": p.get("rank1_lambda2"),
           "lambda3": p.get("rank1_lambda3"), "rank2_label": p.get("rank2_label"), "n_attractors": p["n_attractors"], "n_starts": p["n_starts"], "n_diverged": p["n_diverged"],
           "n_saturated": p["n_saturated"], "reach": float(out["reach"]), "fixed_points": fps}
    tr = out.get("transients", []); lt = [v for t in tr for v in (t.get("lifetimes") or []) if v is not None]
    row.update(transient_chaos=bool(tr), transient_lifetime_median=float(np.median(lt)) if lt else None, transient_lifetime_max=float(np.max(lt)) if lt else None,
               transient_lands_on=(tr[0].get("lands_on") if tr else None))
    tsec = section(out["transient_tails"][0], CHANNEL)[0] if out.get("transient_tails") else np.zeros(0)
    return row, out["stored"].get("section", np.zeros(0)), (out["tails"][0] if out["tails"] else None), tsec
