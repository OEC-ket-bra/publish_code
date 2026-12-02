"""The closed loop: the trained reservoir run on its own output. One class per method, without a common base.

:class:`CloopEps` -- one readout at feedback gain eps (the gain experiment of Fig. 1; eps = 1 is the ordinary closed loop).
The loop is linear in the output, so it is the map

    s -> tanh( W_cl(eps) s + b ),        W_cl(eps) = A + eps W_in W_out,

on the reservoir state.

:class:`CloopMix` -- several readouts, each run as its own closed loop and mixed with fixed weights (after the predictor
functions of Bagarinao et al.):

    s' = sum_k w_k tanh((A + W_in W_k) s + b),    sum_k w_k = 1,    observation  sum_k w_k W_k s,

with no gain. One readout is the ordinary closed loop (the training-point models of Fig. 3); two readouts with weights (1 - s, s)
are the line between two training points (Figs. 1 and 3), three with barycentric weights a plane (Fig. 2).

Both have the Map interface, which :class:`rcbif.reference_map.ReferenceMap` shares: ``apply`` (one step), ``tangent``
(one step and its Jacobian applied to a frame), ``rollout``, ``readout``, ``size``, ``dt`` and ``reach``. The gain of
CloopEps and the weights of CloopMix are fixed when the model is built; nothing of how a model is measured (windows,
thresholds) is in it. CloopEps also gives ``w_cl``, its closed-loop matrix W_cl. So
:func:`rcbif.analysis.lyapunov_spectrum` is one routine for the training-point model, the mixture and the target, and
:func:`rcbif.analysis.fixed_point` one Newton for the fixed points of both closed loops.

:func:`state_saturation` -- how much of a reservoir state sits at the rails of tanh.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rcbif.classify import reach_of


def state_saturation(state: np.ndarray, threshold: float = 0.99) -> float:
    """Fraction of reservoir units pinned at tanh's rails (|s| > threshold): a closed loop that has run to the rails sits at a
    fixed point that says nothing about the target (the label 'saturated')."""
    return float(np.mean(np.abs(state) > threshold))


def _rollout(starts: np.ndarray, steps: int, step, readout_t: np.ndarray) -> dict:
    """The rollout of both closed loops: from a stack of reservoir states (or one), ``steps`` times the readout of the states
    (``states @ readout_t``) and one step of the loop (``step(states)``).

    Returns ``observations`` (steps x n_starts x d): the readout of the state *before* each update, so ``observations[0]``
    reads out ``starts``; ``final_states``; and ``diverged_at``, the step after which a state was first not finite (-1 when
    every state stayed finite). There the whole stack stops: ``observations`` ends with that step's row, and
    ``final_states`` holds the states after it.
    """
    states = np.array(starts, float, copy=True)
    if states.ndim == 1:
        states = states[None, :]
    observations = np.empty((steps, states.shape[0], readout_t.shape[1]))
    diverged_at = -1
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(steps):
            observations[t] = states @ readout_t
            states = step(states)
            if not np.all(np.isfinite(states)):
                diverged_at = t
                observations = observations[: t + 1]
                break
    return {"observations": observations, "final_states": states, "diverged_at": diverged_at}


@dataclass(frozen=True, eq=False)
class CloopEps:
    """The closed loop of one readout at feedback gain eps: s -> tanh((A + eps W_in W_out) s + b). ``training_states``
    are the design rows the readout was fitted on, ``training_series`` the samples they predict (the classifier's scale).
    The model is fixed once built: ``w_cl`` = W_cl is built from its fields then."""

    w_res: np.ndarray
    w_in: np.ndarray
    bias: np.ndarray
    w_out: np.ndarray
    dt: float  # sampling interval of the training data (time units per step)
    training_states: np.ndarray
    training_series: np.ndarray
    eps: float = 1.0  # the feedback gain
    # W_cl = A + eps W_in W_out, built once from the fields above (a point's analysis takes it at every step)
    w_cl: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "w_cl", self.w_res + float(self.eps) * (self.w_in @ self.w_out))

    @property
    def size(self) -> int:
        return self.w_res.shape[0]

    @property
    def reach(self) -> float:
        """The reach of the training data (:func:`rcbif.classify.reach_of`): the scale of the fitted attractor."""
        return reach_of(self.training_series)

    def readout(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(states) @ self.w_out.T

    # -- the Map interface (the module docstring)
    def apply(self, states: np.ndarray) -> np.ndarray:
        """One step of the closed loop, s -> tanh(W_cl s + b), for a state or a stack of states."""
        return np.tanh(np.asarray(states, float) @ self.w_cl.T + self.bias)

    def tangent(self, state: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(next state, Jacobian at ``state`` applied to ``frame``): the tangent step of the closed loop."""
        applied = np.tanh(self.w_cl @ np.asarray(state, float) + self.bias)
        return applied, (1.0 - applied**2)[:, None] * (self.w_cl @ np.asarray(frame, float))

    def rollout(self, starts: np.ndarray, steps: int) -> dict:
        """Iterate the closed loop from a stack of reservoir states (:func:`_rollout`)."""
        w_cl_t = np.ascontiguousarray(self.w_cl.T)
        return _rollout(
            starts, steps, lambda states: np.tanh(states @ w_cl_t + self.bias), np.ascontiguousarray(self.w_out.T)
        )


class CloopMix:
    """The closed loop of K readouts ``w_outs`` with weights ``weights`` (model mixing; none for one readout). ``dt`` is the
    sampling interval, ``reach`` the extent of the training data (physical units: the scale the thresholds of a measurement are
    fractions of)."""

    def __init__(self, res, w_outs, weights=None, *, dt, reach):
        w_outs = [np.asarray(W, float) for W in w_outs]
        w = np.ones(1) if weights is None else np.asarray(weights, float)
        if len(w) != len(w_outs) or abs(float(np.sum(w)) - 1.0) > 1e-12:
            raise ValueError("one weight per readout, summing to 1 (none for one readout)")
        self.res = res
        self.weights = w
        self.w_out = sum(wk * Wk for wk, Wk in zip(w, w_outs))  # the observation: the mixed readout
        self.w_cls = [res.A + res.W_in @ Wk for Wk in w_outs]  # each model's closed-loop matrix A + W_in W_k
        self.w_cls_t = [np.ascontiguousarray(W.T) for W in self.w_cls]  # transposed, for a stack of states in rows
        self.w_out_t = np.ascontiguousarray(self.w_out.T)
        self.b = res.b
        self.dt = float(dt)
        self.size = res.n
        self.reach = float(reach)

    # -- the Map interface (the module docstring) and batched helpers
    def apply(self, states):
        S = np.asarray(states, float)
        out = self.weights[0] * np.tanh(S @ self.w_cls_t[0] + self.b)
        for k in range(1, len(self.w_cls)):
            out = out + self.weights[k] * np.tanh(S @ self.w_cls_t[k] + self.b)
        return out

    def tangent(self, state, frame):
        s = np.asarray(state, float)
        F = np.asarray(frame, float)
        new = np.zeros_like(s)
        JF = np.zeros_like(F)
        for wk, W in zip(self.weights, self.w_cls):
            th = np.tanh(W @ s + self.b)
            new += wk * th
            JF += wk * ((1.0 - th**2)[:, None] * (W @ F))
        return new, JF

    def readout(self, S):
        return np.asarray(S, float) @ self.w_out_t

    def rollout(self, starts, steps):
        """Iterate the mixture from a stack of reservoir states (:func:`_rollout`, one step being :meth:`apply`)."""
        return _rollout(starts, steps, self.apply, self.w_out_t)
