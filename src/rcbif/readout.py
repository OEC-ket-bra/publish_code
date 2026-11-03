"""Driving the reservoir, fitting the linear readout, and the trained closed loop.

The predictor studied in the paper is

    r_{t+1} = tanh( W_res r_t + eps * W_in u_t + b ),      u_{t+1} = W_out r_{t+1},

where ``u_t`` is the predictor's own output fed back through the input layer
with a gain ``eps``. At eps = 1 this is the ordinary trained closed loop; the
sweeps of the paper vary eps and nothing else. Since the loop is linear in
``u``, the whole closed loop is the map

    s -> tanh( W_cl(eps) s + b ),        W_cl(eps) = W_res + eps * W_in W_out,

on the reservoir state ``s``, which is what :class:`ClosedLoop` iterates.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from rcbif.reservoir import Reservoir


def drive(w_in: np.ndarray, w_res: np.ndarray, bias: np.ndarray, series: np.ndarray,
          warmup: int, rows: int, init_state_amp: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Teacher-force the reservoir with ``series`` and return ``rows`` (state, next-sample) pairs.

    The first ``warmup`` samples wash out the initial state ``init_state_amp * 1``.
    Pair ``k`` is the state after consuming ``series[0 .. warmup + k - 1]``
    together with the sample it should predict, ``series[warmup + k]``.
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
    return states, series[warmup:warmup + rows]


def fit_readout(states: np.ndarray, targets: np.ndarray, regularization: float = 0.0) -> np.ndarray:
    """Least-squares readout W_out (dim_out x N): ``targets ~ states @ W_out.T``.

    Ridge regularisation is applied through the augmented system (``sqrt(lambda) I``
    stacked under the design matrix); the paper's runs use lambda = 0.
    """
    n = states.shape[1]
    design = np.vstack([states, np.sqrt(regularization) * np.eye(n)])
    rhs = np.vstack([targets, np.zeros((n, targets.shape[1]))])
    solution, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    return solution.T


@dataclass
class ClosedLoop:
    """A trained predictor: the machine (W_res, W_in, b), the readout W_out, and the training data."""

    w_res: np.ndarray
    w_in: np.ndarray
    bias: np.ndarray
    w_out: np.ndarray
    dt: float                       # sampling interval of the training data (time units per step)
    training_states: np.ndarray     # the design rows the readout was fitted on (rows x N)
    training_series: np.ndarray     # the samples those rows were fitted to (rows x 3), all segments
    gain: float                     # input strength (column norm of W_in)
    input_kind: str                 # "analytic" or "random"
    reservoir: Reservoir | None = None

    @property
    def size(self) -> int:
        return self.w_res.shape[0]

    @property
    def reach(self) -> float:
        """The largest per-coordinate extent of the training data: the scale of the fitted attractor."""
        return float(np.max(np.ptp(self.training_series, axis=0)))

    def with_readout(self, w_out: np.ndarray) -> "ClosedLoop":
        """The same machine with another readout (used for the mixed readouts of the (eps, p) plane)."""
        return replace(self, w_out=np.asarray(w_out, float))

    def matrix(self, eps: float) -> np.ndarray:
        """W_cl(eps) = W_res + eps W_in W_out."""
        return self.w_res + float(eps) * (self.w_in @ self.w_out)

    def readout(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(states) @ self.w_out.T

    # -- the Map interface shared with rcbif.reference_map.ReferenceMap -------------------------------
    def apply(self, states: np.ndarray, eps: float, w_cl: np.ndarray | None = None) -> np.ndarray:
        """One step of the closed loop, s -> tanh(W_cl(eps) s + b), for a state or a stack of states."""
        w_cl = self.matrix(eps) if w_cl is None else w_cl
        return np.tanh(np.asarray(states, float) @ w_cl.T + self.bias)

    def tangent(self, state: np.ndarray, frame: np.ndarray, eps: float,
                w_cl: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(next state, Jacobian at ``state`` applied to ``frame``): the tangent step of the closed loop."""
        w_cl = self.matrix(eps) if w_cl is None else w_cl
        applied = np.tanh(w_cl @ np.asarray(state, float) + self.bias)
        return applied, (1.0 - applied ** 2)[:, None] * (w_cl @ np.asarray(frame, float))

    def rollout(self, eps: float, starts: np.ndarray, steps: int) -> dict:
        """Iterate the closed loop from a stack of reservoir states.

        Returns ``observations`` (steps x n_starts x 3): the readout of the
        state *before* each update, so ``observations[0]`` reads out ``starts``;
        ``final_states``; and ``diverged_at`` (-1 when every state stayed finite).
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

    def describe(self) -> dict:
        return {"size": self.size, "gain": self.gain, "input_kind": self.input_kind, "dt": self.dt,
                "training_rows": int(self.training_states.shape[0]), "reach": self.reach,
                "w_out_max_abs": float(np.abs(self.w_out).max())}


def train_closed_loop(reservoir: Reservoir, w_in: np.ndarray, bias: np.ndarray,
                      segments: list[tuple[np.ndarray, int, int]], dt: float, gain: float,
                      input_kind: str, regularization: float = 0.0) -> ClosedLoop:
    """Fit one readout on one or more driving segments ``(series, warmup, rows)``.

    Each segment is driven from a fresh initial state with its own washout, so
    no design row mixes two orbits; the rows of all segments are stacked and
    fitted by one least-squares problem.
    """
    states, targets = [], []
    for series, warmup, rows in segments:
        s, t = drive(w_in, reservoir.matrix, bias, series, warmup, rows)
        states.append(s)
        targets.append(t)
    states, targets = np.vstack(states), np.vstack(targets)
    w_out = fit_readout(states, targets, regularization)
    return ClosedLoop(w_res=reservoir.matrix, w_in=w_in, bias=bias, w_out=w_out, dt=float(dt),
                      training_states=states, training_series=targets, gain=float(gain),
                      input_kind=input_kind, reservoir=reservoir)
