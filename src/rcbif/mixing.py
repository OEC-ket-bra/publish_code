"""The closed loop of several readouts combined as MODELS (Method 1 of the paper, after Bagarinao's predictor functions):

    s' = sum_k w_k tanh((A + W_in W_k) s + b),    sum_k w_k = 1,    observation  sum_k w_k W_k s.

One readout is the ordinary closed loop; two readouts with weights (1 - s, s) are the line between two samples, three with
barycentric weights a plane. :class:`Loop` has the Map interface (``apply``, ``tangent``, ``dt``, ``size``) of
:func:`rcbif.analysis.lyapunov_spectrum`, so the same Lyapunov routine serves the single model and the mixture, and it carries
the divergence rule of the sweeps (an output farther than ``runaway`` reaches from the data's centre has left the target),
batched rollouts, a batched lambda_1, Newton for the fixed points of the mixed map, and the seeds Newton starts from.
"""

from __future__ import annotations

import numpy as np

from rcbif import analysis
from rcbif.readout import ClosedLoop


class Loop:
    """The closed loop of K readouts ``w_outs`` with weights ``weights`` (model mixing). ``dt`` is the sampling interval, ``th``
    the classifier's constants, ``reach`` and ``centre`` (physical units) the divergence rule's scale, ``le_steps`` the default
    Lyapunov window, ``listen_steps`` the length of the constant-input listening that seeds Newton at an equilibrium."""

    def __init__(self, res, w_outs, weights=None, *, dt, th, reach=40.0, centre=0.0, le_steps=4000, listen_steps=1000, training_series=None):
        w_outs = [np.asarray(W, float) for W in w_outs]; w = np.ones(1) if weights is None or len(w_outs) == 1 else np.asarray(weights, float)
        if len(w) != len(w_outs) or abs(float(np.sum(w)) - 1.0) > 1e-12:
            raise ValueError("one weight per readout, summing to 1")
        self.res = res; self.w_out = sum(wk * Wk for wk, Wk in zip(w, w_outs)); self.ws = w
        self.Ws = [res.a + res.w_in @ Wk for Wk in w_outs] if len(w_outs) > 1 else [res.a + res.w_in @ self.w_out]
        self.WsT = [np.ascontiguousarray(W.T) for W in self.Ws]; self.w_outT = np.ascontiguousarray(self.w_out.T); self.b = res.b
        self.dt = float(dt); self.size = res.n; self.th = th; self.le_steps = int(le_steps); self.listen_steps = int(listen_steps)
        self.reach = float(reach); self.centre = float(centre); self.blowup = np.inf
        self.training_series = None if training_series is None else np.asarray(training_series, float)   # the data's centre for the divergence rule of the sweep
        self.cl = ClosedLoop(w_res=res.a, w_in=res.w_in, bias=res.b, w_out=self.w_out, dt=self.dt, training_states=np.zeros((0, res.n)),
                             training_series=np.zeros((0, 1)), gain=res.gain, input_kind="preshaped")

    @property
    def single(self):
        return len(self.Ws) == 1

    # -- the Map interface (rcbif.analysis.lyapunov_spectrum) and batched helpers
    def apply(self, states, eps=1.0, w_cl=None):
        S = np.asarray(states, float); out = self.ws[0] * np.tanh(S @ self.WsT[0] + self.b)
        for k in range(1, len(self.Ws)):
            out = out + self.ws[k] * np.tanh(S @ self.WsT[k] + self.b)
        return out

    def tangent(self, state, frame, eps=1.0, w_cl=None):
        s = np.asarray(state, float); F = np.asarray(frame, float); new = np.zeros_like(s); JF = np.zeros_like(F)
        for wk, W in zip(self.ws, self.Ws):
            th = np.tanh(W @ s + self.b); new += wk * th; JF += wk * ((1.0 - th ** 2)[:, None] * (W @ F))
        return new, JF

    def matrix(self, eps=1.0):
        if not self.single:
            raise ValueError("a mixture has no single closed-loop matrix")
        return self.Ws[0]

    def readout(self, S):
        return np.asarray(S, float) @ self.w_outT

    def jacobian(self, s):
        return self.tangent(s, np.eye(self.res.n))[1]

    def escaped(self, x):
        """Outputs (physical units) that have left the target: not finite or farther than ``runaway`` reaches from the centre."""
        x = np.asarray(x, float)
        return ~np.isfinite(x) | (np.abs(x - self.centre) > self.th.runaway * self.reach)

    def rollout(self, eps, starts, steps):
        """The contract of :meth:`rcbif.readout.ClosedLoop.rollout` (``eps`` ignored): ``observations`` (steps x n_starts x d) =
        the readout of the state before each update, ``final_states``, ``diverged_at`` (-1 when every state stayed finite)."""
        S = np.array(starts, float, copy=True)
        if S.ndim == 1:
            S = S[None, :]
        obs = np.empty((steps, S.shape[0], self.w_out.shape[0])); diverged_at = -1
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(steps):
                obs[t] = S @ self.w_outT
                S = self.apply(S)
                if not np.all(np.isfinite(S)):
                    diverged_at = t; obs = obs[: t + 1]
                    break
        return {"observations": obs, "final_states": S, "diverged_at": diverged_at}

    def find_fixed_points(self, seeds, merge_tol=1e-6):
        """Distinct fixed points Newton reaches from ``seeds``, in the format of :func:`rcbif.analysis.find_fixed_points`
        (state, readout, multipliers, max_modulus, saturation)."""
        out = []
        for f in self.fixed_points(seeds, merge=merge_tol):
            mu = np.linalg.eigvals(self.jacobian(f["state"]))
            out.append({"state": f["state"], "readout": self.readout(f["state"]), "multipliers": mu, "max_modulus": float(np.abs(mu).max()), "saturation": f["saturation"]})
        return out

    def rollout_escaping(self, S0, steps, keep_from=0):
        """Batched rollout with the divergence rule applied on the way: outputs (kept rows, n_starts) from step keep_from on
        (nan once a start has escaped), final states, escaped flags per start."""
        S = np.atleast_2d(np.asarray(S0, float)).copy(); m = S.shape[0]; esc = np.zeros(m, bool); keep = []
        with np.errstate(all="ignore"):
            for k in range(steps):
                o = (S @ self.w_outT)[:, 0]; bad = self.escaped(o)
                if bad.any():
                    esc |= bad; S[bad] = 0.0
                if k >= keep_from:
                    keep.append(np.where(esc, np.nan, o))
                S = self.apply(S)
        return (np.array(keep) if keep else np.zeros((0, m))), S, esc

    def lyapunov(self, s0, steps=None, count=3):
        """The Benettin routine along the loop's own orbit from s0 (per time unit; nan if the orbit escapes). The routine asks the
        model for its matrix only to hand it back to apply / tangent, which ignore it here, so a mixture passes Ws[0] to keep the
        same code path (the mixed map's own tangent is used either way)."""
        steps = self.le_steps if steps is None else int(steps)
        le = analysis.lyapunov_spectrum(self, 1.0, np.asarray(s0, float), count=count, steps=steps, w_cl=self.Ws[0])
        if not le["valid"] or self.escaped(float((np.asarray(le["end_state"]) @ self.w_outT)[0])):
            return [float("nan")] * count
        return [float(v) for v in le["per_time"]]

    def lyap1_batch(self, S0, steps, seed=0):
        """lambda_1 (per time unit) along the orbits of several starts at once (one tangent vector each); nan for an escaping orbit."""
        S = np.atleast_2d(np.asarray(S0, float)).copy(); m = S.shape[0]
        V = np.random.default_rng(seed).standard_normal((m, self.res.n)); V /= np.linalg.norm(V, axis=1, keepdims=True); logs = np.zeros(m); bad = np.zeros(m, bool)
        with np.errstate(all="ignore"):
            for _ in range(steps):
                new = np.zeros_like(S); JV = np.zeros_like(V)
                for wk, WT in zip(self.ws, self.WsT):
                    th = np.tanh(S @ WT + self.b); new += wk * th; JV += wk * (1.0 - th ** 2) * (V @ WT)
                nv = np.linalg.norm(JV, axis=1); bad |= ~np.isfinite(nv) | (nv <= 0) | self.escaped((new @ self.w_outT)[:, 0])
                nv = np.where(bad, 1.0, nv); logs += np.log(nv); V = JV / nv[:, None]; S = np.where(bad[:, None], 0.0, new)
        lam = logs / (steps * self.dt); lam[bad] = np.nan
        return lam

    # -- fixed points
    def newton(self, s0, tol=1e-12):
        """A fixed point from s0: the damped Newton of :mod:`rcbif.analysis` for one matrix, the same iteration on the mixed map otherwise."""
        if self.single:
            fp = analysis.fixed_point(self.cl, 1.0, s0, w_cl=self.Ws[0], tol=tol)
            return fp["state"], bool(fp["converged"]), float(fp["residual"])
        s = np.asarray(s0, float).copy(); I = np.eye(self.res.n); r = np.inf
        with np.errstate(all="ignore"):
            for _ in range(200):
                new, J = self.tangent(s, I); g = new - s; r = float(np.max(np.abs(g)))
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
                    s_try = s + step * d; g_try = self.apply(s_try) - s_try
                    if np.all(np.isfinite(g_try)) and np.max(np.abs(g_try)) < r:
                        break
                    step *= 0.5
                else:
                    return s, False, r
                s = s_try
        return s, False, r

    def multipliers(self, s, k=4):
        mu = np.linalg.eigvals(self.jacobian(s)); return mu[np.argsort(-np.abs(mu))][:k]

    def fixed_points(self, seeds, merge=1e-6):
        """Distinct fixed points reached by Newton from the seeds: dicts (state, x (physical), multipliers, stable, saturation = rails fraction)."""
        found = []
        for s0 in seeds:
            s, ok, r = self.newton(s0)
            if not ok or any(np.linalg.norm(s - f["state"]) < merge for f in found):
                continue
            mu = self.multipliers(s)
            found.append({"state": s, "x": float((s @ self.w_outT)[0]), "multipliers": mu, "stable": bool(np.max(np.abs(mu)) < 1.0), "saturation": analysis.state_saturation(s)})
        return found

    def listen_seed(self, x, steps=None):
        """The reservoir state after listening to the constant input x (an equilibrium's observation): the loop's fixed point there, if the model is good."""
        steps = self.listen_steps if steps is None else int(steps)
        s = np.zeros(self.res.n); wu = self.res.w_in[:, 0] * float(x)
        for _ in range(steps):
            s = np.tanh(self.res.a @ s + wu + self.b)
        return s

    def pinv_seed(self, x):
        return np.clip(np.linalg.pinv(self.w_out) @ np.atleast_1d(float(x)), -0.999, 0.999)

    def equilibrium_seeds(self, xs):
        """Newton seeds: the origin of state space, the linearised guess (single model), and the listening and pinv states at each
        observed equilibrium value in ``xs``."""
        out = [np.zeros(self.res.n)]
        if self.single:
            out.append(analysis.linear_fixed_point_guess(self.cl, 1.0, w_cl=self.Ws[0]))
        for x in xs:
            out += [self.listen_seed(x), self.pinv_seed(x)]
        return out
