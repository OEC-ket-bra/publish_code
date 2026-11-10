"""The closed loop: the trained reservoir run on its own output. One class per method, without a common base.

:class:`CloopEps` -- one readout at feedback gain eps (the gain experiment of Fig. 1; eps = 1 is the ordinary closed loop).
The loop is linear in the output, so it is the map

    s -> tanh( W_cl(eps) s + b ),        W_cl(eps) = A + eps W_in W_out,

on the reservoir state.

:class:`CloopMix` -- several readouts combined as MODELS (Method 1 of the paper, after Bagarinao's predictor functions):

    s' = sum_k w_k tanh((A + W_in W_k) s + b),    sum_k w_k = 1,    observation  sum_k w_k W_k s,

with no gain. One readout is the ordinary closed loop (the single models of Fig. 3); two readouts with weights (1 - s, s)
are the line between two samples (Figs. 1 and 3), three with barycentric weights a plane (Fig. 2). It also carries the
divergence rule of the sweeps (an output farther than ``runaway`` reaches from the data's centre has left the target),
batched rollouts, Newton for the fixed points of the mixed map, and the seeds Newton starts from.

Both have the Map interface, which :class:`rcbif.reference_map.ReferenceMap` shares: ``apply`` (one step), ``tangent``
(one step and its Jacobian applied to a frame), ``rollout``, ``readout``, ``matrix`` (the closed-loop matrix W_cl, handed
back to ``apply`` / ``tangent``; None where no one matrix gives the map: a mixture of two or more readouts, the target),
``size``, ``dt`` and ``reach``; a mixture ignores the ``eps`` and ``w_cl`` these take. So
:func:`rcbif.analysis.lyapunov_spectrum` is one routine for the single model, the mixture and the target;
:func:`rcbif.sweep.measure_point` branches on the class where they differ.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rcbif import analysis
from rcbif.run_reservoir import reach_of


@dataclass
class CloopEps:
    """The closed loop of one readout at feedback gain eps: s -> tanh((A + eps W_in W_out) s + b). ``training_states``
    are the design rows the readout was fitted on, ``training_series`` the samples they predict (the classifier's scale)."""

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
        return reach_of(self.training_series)

    def matrix(self, eps: float) -> np.ndarray:
        """W_cl(eps) = A + eps W_in W_out."""
        return self.w_res + float(eps) * (self.w_in @ self.w_out)

    def readout(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(states) @ self.w_out.T

    # -- the Map interface (the module docstring)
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


class CloopMix:
    """The closed loop of K readouts ``w_outs`` with weights ``weights`` (model mixing). ``dt`` is the sampling interval,
    ``th`` the classifier's constants, ``reach`` and ``centre`` (physical units) the divergence rule's scale, ``le_steps``
    the default Lyapunov window, ``listen_steps`` the length of the constant-input listening that seeds Newton at an
    equilibrium."""

    def __init__(
        self,
        res,
        w_outs,
        weights=None,
        *,
        dt,
        th,
        reach=40.0,
        centre=0.0,
        le_steps=4000,
        listen_steps=1000,
        training_series=None,
    ):
        w_outs = [np.asarray(W, float) for W in w_outs]
        w = np.ones(1) if weights is None or len(w_outs) == 1 else np.asarray(weights, float)
        if len(w) != len(w_outs) or abs(float(np.sum(w)) - 1.0) > 1e-12:
            raise ValueError("one weight per readout, summing to 1")
        self.res = res
        self.weights = w
        self.w_out = sum(wk * Wk for wk, Wk in zip(w, w_outs))  # the observation: the mixed readout
        self.w_cls = [res.A + res.W_in @ Wk for Wk in w_outs]  # each model's closed-loop matrix A + W_in W_k
        self.w_cls_t = [np.ascontiguousarray(W.T) for W in self.w_cls]  # transposed, for a stack of states in rows
        self.w_out_t = np.ascontiguousarray(self.w_out.T)
        self.b = res.b
        self.dt = float(dt)
        self.size = res.n
        self.th = th
        self.le_steps = int(le_steps)
        self.listen_steps = int(listen_steps)
        self.reach = float(reach)
        self.centre = float(centre)
        self.blowup = np.inf
        self.training_series = (
            None if training_series is None else np.asarray(training_series, float)
        )  # the data's centre for the divergence rule of the sweep
        # one readout as the CloopEps at eps = 1, for the Newton and the linear guess of rcbif.analysis
        self.cl = CloopEps(
            w_res=res.A,
            w_in=res.W_in,
            bias=res.b,
            w_out=self.w_out,
            dt=self.dt,
            training_states=np.zeros((0, res.n)),
            training_series=np.zeros((0, 1)),
        )

    @property
    def single(self):
        return len(self.w_cls) == 1

    # -- the Map interface (the module docstring) and batched helpers
    def apply(self, states, eps=1.0, w_cl=None):
        S = np.asarray(states, float)
        out = self.weights[0] * np.tanh(S @ self.w_cls_t[0] + self.b)
        for k in range(1, len(self.w_cls)):
            out = out + self.weights[k] * np.tanh(S @ self.w_cls_t[k] + self.b)
        return out

    def tangent(self, state, frame, eps=1.0, w_cl=None):
        s = np.asarray(state, float)
        F = np.asarray(frame, float)
        new = np.zeros_like(s)
        JF = np.zeros_like(F)
        for wk, W in zip(self.weights, self.w_cls):
            th = np.tanh(W @ s + self.b)
            new += wk * th
            JF += wk * ((1.0 - th**2)[:, None] * (W @ F))
        return new, JF

    def matrix(self, eps=1.0):
        """The closed-loop matrix of one readout; None for a mixture of two or more (no one matrix gives the map)."""
        return self.w_cls[0] if self.single else None

    def readout(self, S):
        return np.asarray(S, float) @ self.w_out_t

    def jacobian(self, s):
        return self.tangent(s, np.eye(self.res.n))[1]

    def escaped(self, x):
        """Outputs (physical units) that have left the target: not finite or farther than ``runaway`` reaches from the centre."""
        x = np.asarray(x, float)
        return ~np.isfinite(x) | (np.abs(x - self.centre) > self.th.runaway * self.reach)

    def rollout(self, eps, starts, steps):
        """The contract of :meth:`CloopEps.rollout` (``eps`` ignored): ``observations`` (steps x n_starts x d) =
        the readout of the state before each update, ``final_states``, ``diverged_at`` (-1 when every state stayed finite)."""
        S = np.array(starts, float, copy=True)
        if S.ndim == 1:
            S = S[None, :]
        obs = np.empty((steps, S.shape[0], self.w_out.shape[0]))
        diverged_at = -1
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(steps):
                obs[t] = S @ self.w_out_t
                S = self.apply(S)
                if not np.all(np.isfinite(S)):
                    diverged_at = t
                    obs = obs[: t + 1]
                    break
        return {"observations": obs, "final_states": S, "diverged_at": diverged_at}

    def find_fixed_points(self, seeds, merge_tol=1e-6):
        """Distinct fixed points Newton reaches from ``seeds``, in the format of :func:`rcbif.analysis.find_fixed_points`
        (state, readout, multipliers, max_modulus, saturation)."""
        out = []
        for f in self.fixed_points(seeds, merge=merge_tol):
            mu = np.linalg.eigvals(self.jacobian(f["state"]))
            out.append(
                {
                    "state": f["state"],
                    "readout": self.readout(f["state"]),
                    "multipliers": mu,
                    "max_modulus": float(np.abs(mu).max()),
                    "saturation": f["saturation"],
                }
            )
        return out

    def rollout_escaping(self, S0, steps, keep_from=0):
        """Batched rollout with the divergence rule applied on the way: outputs (kept rows, n_starts) from step keep_from on
        (nan once a start has escaped), final states, escaped flags per start."""
        S = np.atleast_2d(np.asarray(S0, float)).copy()
        m = S.shape[0]
        esc = np.zeros(m, bool)
        keep = []
        with np.errstate(all="ignore"):
            for k in range(steps):
                o = (S @ self.w_out_t)[:, 0]
                bad = self.escaped(o)
                if bad.any():
                    esc |= bad
                    S[bad] = 0.0
                if k >= keep_from:
                    keep.append(np.where(esc, np.nan, o))
                S = self.apply(S)
        return (np.array(keep) if keep else np.zeros((0, m))), S, esc

    def lyapunov(self, s0, steps=None, count=3):
        """The Benettin routine along the loop's own orbit from s0 (per time unit; nan if the orbit escapes)."""
        steps = self.le_steps if steps is None else int(steps)
        le = analysis.lyapunov_spectrum(self, 1.0, np.asarray(s0, float), count=count, steps=steps)
        if not le["valid"] or self.escaped(float((np.asarray(le["end_state"]) @ self.w_out_t)[0])):
            return [float("nan")] * count
        return [float(v) for v in le["per_time"]]

    # -- fixed points
    def newton(self, s0, tol=1e-12):
        """A fixed point from s0: the damped Newton of :mod:`rcbif.analysis` for one matrix, the same iteration on the mixed map otherwise."""
        if self.single:
            fp = analysis.fixed_point(self.cl, 1.0, s0, w_cl=self.w_cls[0], tol=tol)
            return fp["state"], bool(fp["converged"]), float(fp["residual"])
        s = np.asarray(s0, float).copy()
        I = np.eye(self.res.n)
        r = np.inf
        with np.errstate(all="ignore"):
            for _ in range(200):
                new, J = self.tangent(s, I)
                g = new - s
                r = float(np.max(np.abs(g)))
                if not np.isfinite(r):
                    return s, False, r
                if r < tol:
                    return s, True, r
                try:
                    d = np.linalg.solve(J - I, -g)
                except np.linalg.LinAlgError:
                    return s, False, r
                step = 1.0
                for _ in range(30):
                    s_try = s + step * d
                    g_try = self.apply(s_try) - s_try
                    if np.all(np.isfinite(g_try)) and np.max(np.abs(g_try)) < r:
                        break
                    step *= 0.5
                else:
                    return s, False, r
                s = s_try
        return s, False, r

    def multipliers(self, s, k=4):
        mu = np.linalg.eigvals(self.jacobian(s))
        return mu[np.argsort(-np.abs(mu))][:k]

    def fixed_points(self, seeds, merge=1e-6):
        """Distinct fixed points reached by Newton from the seeds: dicts (state, x (physical), multipliers, stable, saturation = rails fraction)."""
        found = []
        for s0 in seeds:
            s, ok, r = self.newton(s0)
            if not ok or any(np.linalg.norm(s - f["state"]) < merge for f in found):
                continue
            mu = self.multipliers(s)
            found.append(
                {
                    "state": s,
                    "x": float((s @ self.w_out_t)[0]),
                    "multipliers": mu,
                    "stable": bool(np.max(np.abs(mu)) < 1.0),
                    "saturation": analysis.state_saturation(s),
                }
            )
        return found

    def listen_seed(self, x, steps=None):
        """The reservoir state after listening to the constant input x (an equilibrium's observation): the loop's fixed point there, if the model is good."""
        steps = self.listen_steps if steps is None else int(steps)
        s = np.zeros(self.res.n)
        wu = self.res.W_in[:, 0] * float(x)
        for _ in range(steps):
            s = np.tanh(self.res.A @ s + wu + self.b)
        return s

    def pinv_seed(self, x):
        return np.clip(np.linalg.pinv(self.w_out) @ np.atleast_1d(float(x)), -0.999, 0.999)

    def equilibrium_seeds(self, xs):
        """Newton seeds: the origin of state space, the linearised guess (single model), and the listening and pinv states at each
        observed equilibrium value in ``xs``."""
        out = [np.zeros(self.res.n)]
        if self.single:
            out.append(analysis.linear_fixed_point_guess(self.cl, 1.0, w_cl=self.w_cls[0]))
        for x in xs:
            out += [self.listen_seed(x), self.pinv_seed(x)]
        return out
