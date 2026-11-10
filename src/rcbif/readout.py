"""Driving the reservoir, fitting the linear readout, and the closed loop of one readout at a feedback gain.

The reservoir is driven by the series (teacher forcing),

    s_{t+1} = tanh( A s_t + W_in u_t + b ),

and the readout W_out is fitted by least squares so that W_out s_t predicts u_t. The trained predictor feeds its own output
back through the input layer; since the loop is linear in the output, it is the map

    s -> tanh( W_cl(eps) s + b ),        W_cl(eps) = A + eps W_in W_out,

on the reservoir state, which :class:`ClosedLoop` iterates (eps = 1: the ordinary closed loop; the gain experiment of Fig. 1
varies eps). The mixture of several readouts (Fig. 1-3) is :class:`rcbif.mixing.Loop`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def drive(
    w_in: np.ndarray,
    w_res: np.ndarray,
    bias: np.ndarray,
    series: np.ndarray,
    warmup: int,
    rows: int,
    init_state_amp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Teacher-force the reservoir with ``series`` and return ``rows`` (state, next-sample) pairs.

    The first ``warmup`` samples wash out the initial state ``init_state_amp * 1``. Pair ``k`` is the state after consuming
    ``series[0 .. warmup + k - 1]`` together with the sample it should predict, ``series[warmup + k]``.
    """
    series = np.asarray(series, float)
    if series.shape[0] < warmup + rows:
        raise ValueError(f"series has {series.shape[0]} samples; warmup + rows = {warmup + rows} needed")
    n = w_res.shape[0]
    state = init_state_amp * np.ones(n)
    states = np.empty((rows, n))
    for t in range(warmup + rows):
        if t >= warmup:
            states[t - warmup] = state
        state = np.tanh(w_in @ series[t] + w_res @ state + bias)
    return states, series[warmup : warmup + rows]


def drive_series(res, u):
    """states[t] has seen u_0 .. u_{t-1} (states[0] = 0) and predicts u_t, for a series u of shape (T, d); one extra row after the
    last input."""
    u = np.asarray(u, float)
    s, _ = drive(res.W_in, res.A, res.b, np.vstack([u, u[-1:]]), 0, u.shape[0] + 1)
    return s


def drive_states(res, x):
    """states[t] has seen x_0 .. x_{t-1} (states[0] = 0) and predicts x_t, for a scalar series x; one extra row after the last
    input."""
    x = np.asarray(x, float).reshape(-1, 1)
    s, _ = drive(res.W_in, res.A, res.b, np.vstack([x, x[-1:]]), 0, x.shape[0] + 1)
    return s


def fit_readout(
    states: np.ndarray, targets: np.ndarray, regularization: float = 0.0, rcond: float | None = None
) -> tuple[np.ndarray, dict]:
    """The least-squares readout W_out (dim_out x N), ``targets ~ states @ W_out.T``, and what the solve kept.

    The system solved is the ridge system with ``sqrt(regularization) I`` stacked under the design matrix (and zeros under the
    targets); the paper's runs use regularization 0, so the N stacked rows are zero and the solution is the minimum-norm least-
    squares one. ``numpy.linalg.lstsq`` drops the singular values below ``rcond`` times the largest; with ``rcond=None`` (the
    paper's runs) NumPy's default, eps * max(rows + N, N) for the stacked system of rows + N rows. The design matrix of a short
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


@dataclass
class ClosedLoop:
    """The closed loop of one readout at feedback gain eps: s -> tanh((A + eps W_in W_out) s + b). ``training_states`` are the
    design rows the readout was fitted on, ``training_series`` the samples they predict (the classifier's scale)."""

    w_res: np.ndarray
    w_in: np.ndarray
    bias: np.ndarray
    w_out: np.ndarray
    dt: float  # sampling interval of the training data (time units per step)
    training_states: np.ndarray
    training_series: np.ndarray

    @property
    def size(self) -> int:
        return self.w_res.shape[0]

    @property
    def reach(self) -> float:
        """The largest per-coordinate extent of the training data: the scale of the fitted attractor."""
        return float(np.max(np.ptp(self.training_series, axis=0)))

    def matrix(self, eps: float) -> np.ndarray:
        """W_cl(eps) = A + eps W_in W_out."""
        return self.w_res + float(eps) * (self.w_in @ self.w_out)

    def readout(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(states) @ self.w_out.T

    # -- the Map interface shared with rcbif.reference_map.ReferenceMap and rcbif.mixing.Loop
    def apply(self, states: np.ndarray, eps: float, w_cl: np.ndarray | None = None) -> np.ndarray:
        """One step of the closed loop, s -> tanh(W_cl(eps) s + b), for a state or a stack of states."""
        w_cl = self.matrix(eps) if w_cl is None else w_cl
        return np.tanh(np.asarray(states, float) @ w_cl.T + self.bias)

    def tangent(
        self, state: np.ndarray, frame: np.ndarray, eps: float, w_cl: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """(next state, Jacobian at ``state`` applied to ``frame``): the tangent step of the closed loop."""
        w_cl = self.matrix(eps) if w_cl is None else w_cl
        applied = np.tanh(w_cl @ np.asarray(state, float) + self.bias)
        return applied, (1.0 - applied**2)[:, None] * (w_cl @ np.asarray(frame, float))

    def rollout(self, eps: float, starts: np.ndarray, steps: int) -> dict:
        """Iterate the closed loop from a stack of reservoir states.

        Returns ``observations`` (steps x n_starts x d): the readout of the state *before* each update, so ``observations[0]``
        reads out ``starts``; ``final_states``; and ``diverged_at`` (-1 when every state stayed finite).
        """
        w_cl_t = np.ascontiguousarray(self.matrix(eps).T)
        w_out_t = np.ascontiguousarray(self.w_out.T)
        states = np.array(starts, float, copy=True)
        if states.ndim == 1:
            states = states[None, :]
        observations = np.empty((steps, states.shape[0], self.w_out.shape[0]))
        diverged_at = -1
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(steps):
                observations[t] = states @ w_out_t
                states = np.tanh(states @ w_cl_t + self.bias)
                if not np.all(np.isfinite(states)):
                    diverged_at = t
                    observations = observations[: t + 1]
                    break
        return {"observations": observations, "final_states": states, "diverged_at": diverged_at}
