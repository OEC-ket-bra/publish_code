"""Fig. 3, the training-point model: one reservoir trained at one rho, x observed (the two models a mixture is made of), and
whether it reproduces the target at its training point.

Training (:func:`train`): one record of the target's attractor at rho, taken after its transient: warm-up + ``rows`` training
rows + ``check`` rows (+ one window of the sweep, read for the target's largest |x|). The reservoir is driven by x from the
zero state and the readout is fitted by least squares on the training rows. The checks made here are those a sweep does not
make: the one-step fit, and the valid prediction time (the time for which the loop's x stays within ``vpt_error`` standard
deviations -- of the training and check rows -- of the record's, in Lyapunov times of the target's lambda_1 at rho) -- from
the first training state, over the training and check rows, and from ``vpt_starts`` starts in the check rows, for at most
``vpt_max_lyapunov_times`` each.

The verdict (:func:`judge`): the closed loop of a training-point model is the mixture at its own training point, which the
sweep reads as a grid point like any other. The model reproduces its training point when the rank-1 attractor there is
chaotic, its |x| stays below ``absx_ratio_max`` times the target's largest |x| (both read over one window of the sweep), its
three Lyapunov exponents match the target's (lambda_1 and lambda_3 within ``lambda1_ratio`` and ``lambda3_ratio`` times the
target's, |lambda_2| below ``lambda2_abs_max``) and it predicts the record from the first training state for at least
``vpt_min_lyapunov_times``. Every limit is in classifier.json's ``reproduction``.
"""

from __future__ import annotations

import numpy as np

from rcbif.classify import reach_of
from rcbif.closed_loop import CloopMix
from rcbif.lorenz_partial_observe.setup import Setup
from rcbif.lorenz_route.train_point import TrainedModel
from rcbif.run_reservoir import drive, fit

_TRUTH_LS = {}  # the target's exponents at a rho, computed once in a process (they do not depend on the reservoir)


def truth_ls_cached(setup: Setup, rho, u0, total_tu):
    """The target's three Lyapunov exponents at ``rho`` from ``u0`` over ``total_tu`` time units
    (:meth:`rcbif.lorenz_partial_observe.setup.Setup.true_lyapunov`), computed once in a process for each (rho, total_tu): a
    seed study trains at the same rho for every seed. The key leaves ``u0`` out: :func:`train` passes the end of the training
    record, which rho and the setup alone fix (the same start, transient and length at every call), so a key names one u0."""
    key = (round(float(rho), 6), float(total_tu))
    if key not in _TRUTH_LS:
        _TRUTH_LS[key] = setup.true_lyapunov(rho, u0, total_tu=total_tu)
    return _TRUTH_LS[key]


def vpt_from_training_start(loop, S0, truth, lambda1, dt, error_limit):
    """The loop from the first training state against the record ``truth`` from the first training row on: valid while the error
    stays within ``error_limit`` (in the record's units). Returns the valid prediction time in Lyapunov times and whether the
    prediction was still valid at the end of the record."""
    truth = np.asarray(truth, float).ravel()
    x = loop.rollout(np.asarray(S0, float)[None, :], truth.size)["observations"][:, 0, 0]
    error = np.full(truth.size, np.inf)  # a loop that stops being finite is in error from there on
    error[: x.size] = np.abs(x - truth[: x.size])
    crossed = np.flatnonzero(~(error <= error_limit))
    k = int(crossed[0]) if crossed.size else truth.size
    return k * dt * lambda1, bool(not crossed.size)


def vpt_from_check_starts(loop, states, truth, starts, max_steps, lt_steps, error_limit):
    """The valid prediction time from states[start] against truth[start:], per start, in Lyapunov times (``lt_steps`` steps
    each); at most ``max_steps`` steps are followed."""
    truth = np.asarray(truth, float).ravel()
    S = states[starts].copy()
    vpt = np.full(len(starts), np.nan)
    valid = np.ones(len(starts), bool)
    n = int(min(max_steps, truth.size - np.max(starts)))
    with np.errstate(all="ignore"):
        for k in range(n):
            error = np.abs(truth[starts + k] - loop.readout(S)[:, 0])
            bad = valid & ~(error <= error_limit)
            vpt[bad] = (k + 1) / lt_steps
            valid &= ~bad
            if not valid.any():
                break
            S = loop.apply(S)
    vpt[np.isnan(vpt)] = n / lt_steps
    return vpt


def train(setup: Setup, res, rho):
    """The training-point model at rho: its row (the fit, the valid prediction times, the target's exponents and largest |x| at
    rho, M = W_out Q) and the model (:class:`rcbif.lorenz_route.train_point.TrainedModel`: W_out, the fit's NRMSE, the
    training states, the samples they predict, what the least-squares solve kept)."""
    limits = setup.reproduction
    if not setup.attractor_regime(rho):
        raise ValueError(
            f"training point rho = {rho:g}: the target settles on a fixed point there; "
            "a training-point model of Fig. 3 is trained on the chaotic attractor"
        )
    warm, rows, check = setup.warm, setup.rows, setup.check
    window = setup.windows.rollout_steps - setup.windows.rollout_transient  # the tail the sweep reads an attractor over
    traj = setup.attractor_record(rho, warm + rows + check + window)
    x = traj[:, 0]
    states = drive(res, x[: warm + rows + check])
    model = TrainedModel(*fit([(states[warm : warm + rows], x[warm : warm + rows, None])], setup.ridge, setup.rcond))
    truth_ls = truth_ls_cached(setup, rho, traj[warm + rows + check - 1], setup.truth_tu)
    lam = max(truth_ls[0], setup.lambda1_floor)
    lt = 1.0 / (lam * setup.dt)  # the Lyapunov time of the target at rho, in steps
    reach = reach_of(model.training_series)
    loop = CloopMix(res, [model.w_out], dt=setup.dt, reach=reach)
    record = x[warm : warm + rows + check]  # the training and check rows
    error_limit = limits["vpt_error"] * float(np.std(record))
    vpt, capped = vpt_from_training_start(loop, states[warm], record, lam, setup.dt, error_limit)
    starts = warm + rows + np.linspace(0, check - 1, int(limits["vpt_starts"]), dtype=int)
    max_steps = int(round(limits["vpt_max_lyapunov_times"] * lt))
    vpt_check = vpt_from_check_starts(loop, states, x, starts, max_steps, lt, error_limit)
    Mq = res.M(model.w_out)
    row = {
        "rho": float(rho),
        "fit": model.fit,
        "readout": model.readout,
        "vpt_from_start_LT": vpt,
        "vpt_from_start_capped": capped,
        "vpt_mean_LT": float(np.mean(vpt_check)),
        "vpt_min_LT": float(np.min(vpt_check)),
        "truth_ls": truth_ls,
        "truth_absx_max": float(np.abs(x[warm + rows + check :]).max()),
        "reach": reach,
        "M": Mq.tolist(),
        "M_norm": float(np.linalg.norm(Mq)),
        "W_out_norm": float(np.linalg.norm(model.w_out)),
    }
    return row, model


def judge(row, point, tail, limits):
    """Complete, in place, the row of a training-point model with the reading of its closed loop -- ``point``, the row of the
    sweep's grid point at its rho, and ``tail``, the orbit of the rank-1 attractor there (None when there is none) -- and with
    the verdict ``success`` (the limits of ``reproduction``)."""
    row["label"] = point["label"]
    row["loop_ls"] = [float("nan") if point[k] is None else float(point[k]) for k in ("lambda1", "lambda2", "lambda3")]
    row["loop_absx_max"] = None if tail is None else float(np.max(np.abs(np.asarray(tail, float)[:, 0])))
    row["success"] = reproduces(row, limits)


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
    return bool(size_ok and exponents_ok and row["vpt_from_start_LT"] >= limits["vpt_min_lyapunov_times"])
