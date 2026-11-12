"""Fig. 3, the training-point model: ONE reservoir trained at one rho, x observed (the two models a mixture is made of), and whether it
reproduces the target at its training point.

Training (:func:`train`): one record of the target's attractor at rho, taken after its transient: warm-up + ``rows`` training
rows + ``check`` rows (+ ``long_tail`` rows, read for the target's largest |x|). The reservoir is driven by x from the zero state
and the readout is fitted by least squares on the training rows. The checks made here are those a sweep does not make: the
one-step fit, and the valid prediction time -- in-sample (the loop from the first training state against the record, in Lyapunov
times of the target's lambda_1 at rho) and out-of-sample (``VPT_STARTS`` starts in the check rows).

The verdict (:func:`judge`): the closed loop of a training-point model is the mixture at its own training point, which the sweep
measures as a grid point like any other (:func:`rcbif.lorenz_partial_observe.pred_point.measure_point`). The model reproduces its training point when the
rank-1 attractor there is chaotic, its |x| stays below ``absx_ratio_max`` times the target's largest |x|, its three Lyapunov
exponents match the target's (lambda_1 and lambda_3 within ``lambda1_ratio`` and ``lambda3_ratio`` times the target's,
|lambda_2| below ``lambda2_abs_max``) and it predicts the training interval for at least ``vpt_min_lyapunov_times`` Lyapunov
times: the limits of classifier.json's ``reproduction``.
"""

from __future__ import annotations

import numpy as np

from rcbif.closed_loop import CloopMix
from rcbif.lorenz_partial_observe.setup import Setup
from rcbif.run_reservoir import drive, fit, reach_of

VPT_ERROR = 0.5  # a prediction is valid while its error stays below this fraction of the record's standard deviation
VPT_STARTS = 50  # the out-of-sample starts, evenly spaced over the check rows

_TRUTH_LS = {}  # the target's exponents at a rho, computed once in a process


def truth_ls_cached(setup: Setup, rho, u0, total_tu):
    key = (round(float(rho), 6), float(total_tu))
    if key not in _TRUTH_LS:
        _TRUTH_LS[key] = setup.true_lyapunov(rho, u0, total_tu=total_tu)
    return _TRUTH_LS[key]


def vpt_in_sample(loop, S0, truth, lambda1, dt):
    """The reproduction check: the loop from the first training state against the record from the first training row on. Returns
    the valid prediction time in Lyapunov times and whether the prediction was still valid at the end of the record."""
    truth = np.asarray(truth, float).ravel()
    outs, _, _ = loop.rollout_escaping(np.asarray(S0, float)[None, :], truth.size)
    error = np.abs(outs[:, 0] - truth) / np.std(truth)
    crossed = np.flatnonzero(~(error <= VPT_ERROR))
    k = int(crossed[0]) if crossed.size else truth.size
    return k * dt * lambda1, bool(not crossed.size)


def vpt_starts(loop, states, truth, starts, max_steps, lt_steps):
    """The valid prediction time from states[start] against truth[start:], per start, in Lyapunov times (``lt_steps`` steps
    each); at most ``max_steps`` steps are followed."""
    truth = np.asarray(truth, float).ravel()
    sd = float(np.std(truth))
    S = states[starts].copy()
    h = np.full(len(starts), np.nan)
    act = np.ones(len(starts), bool)
    n = int(min(max_steps, truth.size - np.max(starts)))
    with np.errstate(all="ignore"):
        for k in range(n):
            error = np.abs(truth[starts + k] - loop.readout(S)[:, 0]) / sd
            bad = act & ~(error <= VPT_ERROR)
            h[bad] = (k + 1) / lt_steps
            act &= ~bad
            if not act.any():
                break
            S = loop.apply(S)
    h[np.isnan(h)] = n / lt_steps
    return h


def train(setup: Setup, res, rho):
    """The training-point model at rho: its row (the fit, the valid prediction times, the target's exponents and largest |x| at
    rho, M = W_out Q), W_out and the training states."""
    if not setup.attractor_regime(rho):
        raise ValueError(
            f"training point rho = {rho:g}: the target settles on a fixed point there; "
            "a training-point model of Fig. 3 is trained on the chaotic attractor"
        )
    rec = setup.records
    warm, rows, check, tail_len = rec["warm_attractor"], rec["rows"], rec["check"], rec["long_tail"]
    traj = setup.attractor_record(rho, warm + rows + check + tail_len)
    x = traj[:, 0]
    states = drive(res, x[: warm + rows + check])
    w_out, fit_err, S, T, info = fit(
        [(states[warm : warm + rows], x[warm : warm + rows, None])], setup.ridge, setup.rcond
    )
    truth_ls = truth_ls_cached(setup, rho, traj[warm + rows + check - 1], rec["truth_tu"])
    lam = max(truth_ls[0], setup.lambda1_floor)
    lt = 1.0 / (lam * setup.dt)  # the Lyapunov time of the target at rho, in steps
    reach = reach_of(T)
    loop = CloopMix(
        res,
        [w_out],
        dt=setup.dt,
        th=setup.thresholds(),
        reach=reach,
        centre=float(np.mean(T)),
        le_steps=setup.windows.le_steps,
    )
    vpt_in, capped = vpt_in_sample(loop, states[warm], x[warm : warm + rows + check], lam, setup.dt)
    starts = warm + rows + np.linspace(0, check - 1, VPT_STARTS, dtype=int)
    vpt_out = vpt_starts(loop, states, x, starts, 20 * int(lt) + 10, lt)
    Mq = res.M(w_out)
    row = {
        "rho": float(rho),
        "fit": fit_err,
        "readout": info,
        "vpt_in_sample_LT": vpt_in,
        "vpt_in_sample_capped": capped,
        "vpt_mean_LT": float(np.mean(vpt_out)),
        "vpt_min_LT": float(np.min(vpt_out)),
        "truth_ls": truth_ls,
        "truth_absx_max": float(np.abs(x[warm + rows + check :]).max()),
        "reach": reach,
        "M": Mq.tolist(),
        "M_norm": float(np.linalg.norm(Mq)),
        "W_out_norm": float(np.linalg.norm(w_out)),
        "max_abs_train_state": float(np.abs(S).max()),
    }
    return row, w_out, S


def judge(row, point, limits):
    """Complete the row of a training-point model with the reading of its closed loop -- ``point``, the grid point of the sweep
    at its rho, with the |x| maxima of its attractors -- and with the verdict ``success`` (the limits of ``reproduction``)."""
    rank1 = point["attractors"][0] if point["attractors"] else {}
    xmax = point["xmax"][0] if point["xmax"] else []
    row["label"] = point["label"]
    row["loop_ls"] = [
        float("nan") if rank1.get(k) is None else float(rank1[k]) for k in ("lambda1", "lambda2", "lambda3")
    ]
    row["loop_absx_max"] = float(np.max(xmax)) if len(xmax) else None
    row["success"] = reproduces(row, limits)
    return row


def reproduces(row, limits):
    """Whether a judged training-point model reproduces its training point (the module docstring)."""
    if row["label"] != "chaotic" or row["loop_absx_max"] is None or not np.all(np.isfinite(row["loop_ls"])):
        return False
    loop, truth = row["loop_ls"], row["truth_ls"]
    low1, high1 = limits["lambda1_ratio"]
    low3, high3 = limits["lambda3_ratio"]
    size_ok = row["loop_absx_max"] < limits["absx_ratio_max"] * row["truth_absx_max"]
    exponents_ok = (
        low1 <= loop[0] / truth[0] <= high1
        and abs(loop[1]) < limits["lambda2_abs_max"]
        and low3 <= loop[2] / truth[2] <= high3
    )
    return bool(size_ok and exponents_ok and row["vpt_in_sample_LT"] >= limits["vpt_min_lyapunov_times"])
