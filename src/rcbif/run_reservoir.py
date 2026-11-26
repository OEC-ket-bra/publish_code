"""Running the reservoir on a series and fitting its readout.

The reservoir is driven by the series (teacher forcing),

    s_{t+1} = tanh( A s_t + W_in u_t + b ),

and the readout W_out is fitted by least squares so that W_out s_t predicts u_t, without intercept (the paper's protocol; an
intercept would put a constant into each model's tanh in the mixture). The trained reservoir run on its own output is
:mod:`rcbif.closed_loop`. A point is read from the training rows: their reach (the divergence rule's unit) and starts evenly spread
over them.
"""

from __future__ import annotations

import numpy as np


def drive(res, u):
    """Teacher-force the reservoir ``res`` with the series ``u`` (T samples of one or several components) from the zero state.
    Returns the T + 1 states: states[t] has seen u_0 .. u_{t-1} (states[0] = 0) and predicts u_t; the last follows the last sample.
    The caller keeps the rows it needs (after the warm-up, the training rows, the check rows)."""
    u = np.asarray(u, float).reshape(len(u), -1)
    states = np.zeros((u.shape[0] + 1, res.n))
    for t in range(u.shape[0]):
        states[t + 1] = np.tanh(res.W_in @ u[t] + res.A @ states[t] + res.b)
    return states


def state_saturation(state: np.ndarray, threshold: float = 0.99) -> float:
    """Fraction of reservoir units pinned at tanh's rails (|s| > threshold): a closed loop that has run to the rails sits at a
    fixed point that says nothing about the target (the label 'saturated')."""
    return float(np.mean(np.abs(state) > threshold))


def listen_seed(res, v, steps: int) -> np.ndarray:
    """The state of the reservoir ``res`` after listening to the constant input ``v`` (an equilibrium of the target) for
    ``steps`` steps from the zero state (:func:`drive` with v repeated): the fixed point of the driven reservoir,
    s = tanh(A s + W_in v + b). A fixed point of the closed loop whose readout is v satisfies the same equation, so this is
    where Newton starts for the loop's fixed point that stands for the equilibrium."""
    return drive(res, np.tile(np.atleast_1d(np.asarray(v, float)), (int(steps), 1)))[-1]


def fit_readout(
    states: np.ndarray, targets: np.ndarray, regularization: float = 0.0, rcond: float | None = None
) -> tuple[np.ndarray, dict]:
    """The least-squares readout W_out (dim_out x N), ``targets ~ states @ W_out.T``, and what the solve kept.

    The system solved is the ridge system with ``sqrt(regularization) I`` stacked under the design matrix (and zeros under the
    targets); the paper's runs use regularization 0 (all but the baseline of Fig. 2, rossler_full_observe/rc_random.json), so the N
    stacked rows are zero and the solution is the minimum-norm least-squares one. ``numpy.linalg.lstsq`` drops the singular
    values below ``rcond`` times the largest; with ``rcond=None`` (the paper's runs) NumPy's default, eps * max(rows + N, N)
    for the stacked system of rows + N rows. The design matrix of a short
    transient is numerically rank-deficient, so this cut-off decides which directions the readout uses; ``info`` records it:
    ``rows`` (the training rows), ``stacked_rows``, ``rcond`` (the cut-off relative to the largest singular value), ``rank``
    (the singular values kept), ``sv_max``, ``kept_min`` / ``dropped_max`` (the smallest kept and the largest dropped singular
    value relative to the largest; None when none is dropped) and ``w_out_max_abs``.
    """
    n = states.shape[1]
    design = np.vstack([states, np.sqrt(regularization) * np.eye(n)])
    rhs = np.vstack([targets, np.zeros((n, targets.shape[1]))])
    solution, _, rank, sv = np.linalg.lstsq(design, rhs, rcond=rcond)
    cut = np.finfo(float).eps * max(design.shape) if rcond is None else float(rcond)
    rank = int(rank)
    info = {
        "ridge": float(regularization),
        "rows": int(states.shape[0]),
        "stacked_rows": int(design.shape[0]),
        "rcond": float(cut),
        "rank": rank,
        "sv_max": float(sv[0]),
        "kept_min": float(sv[rank - 1] / sv[0]) if rank else None,
        "dropped_max": float(sv[rank] / sv[0]) if rank < sv.size else None,
        "w_out_max_abs": float(np.max(np.abs(solution))),
    }
    return solution.T, info


def fit(pairs, regularization=0.0, rcond=None):
    """pairs: list of (states, targets) -> W_out (d x N) by least squares (no intercept; :func:`fit_readout` with
    ``regularization`` and ``rcond``), the NRMSE of the fit, the stacked states S and targets T, and the solve's ``info``."""
    S = np.vstack([p[0] for p in pairs])
    T = np.vstack([p[1] for p in pairs])
    w_out, info = fit_readout(S, T, regularization, rcond)
    nrmse = float(np.sqrt(np.mean((S @ w_out.T - T) ** 2) / np.mean(np.var(T, axis=0))))
    return w_out, nrmse, S, T, info


def reach_of(series):
    """The largest per-coordinate extent of a series (the training rows): the scale of the fitted attractor, the divergence rule's
    unit."""
    return float(np.max(np.ptp(series, axis=0)))


def even_rows(X, k):
    """``k`` rows of ``X`` evenly spread from the first to the last: the starts of a point."""
    return X[np.linspace(0, X.shape[0] - 1, k).astype(int)]
