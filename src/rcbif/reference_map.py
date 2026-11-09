"""The reference counterpart of the predictor: the map U_eps(u) = phi_dt(eps u), and its (eps, p) mixture.

The predictor learns the time-dt map phi_dt of the target and feeds its output
back through the gain eps. If the readout reproduced phi_dt exactly, the closed
loop's recorded orbit would obey

    U_eps(u) = phi_dt(eps u)                                    (single training point)
    U_{eps,p}(u) = p phi_dt(eps u; A) + (1 - p) phi_dt(eps u; B)  (two readouts mixed with weight p)

These maps are iterated here with the same windows, section and classifier as
the predictor, so a bifurcation diagram of the predictor can be laid beside the
diagram of the map it approximates. No reservoir is involved.

:class:`ReferenceMap` exposes the same Map interface as :class:`~rcbif.readout.ClosedLoop`
(``apply``, ``tangent``, ``rollout``, ``readout``, ``reach``), with the 3-D state
itself as the "reservoir state", so the sweeps and the Lyapunov routine
(:func:`rcbif.analysis.lyapunov_spectrum`) treat both alike. The map is the
same fixed-step DOP853 map that produced the training data
(:func:`rcbif.systems.flow_map`); its Jacobian, for the multipliers of the
fixed points and for the tangent frame of the Lyapunov routine, is taken by
central differences of the map itself (:meth:`ReferenceMap.tangent`), the derivative
of the discrete map as for the closed loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import fsolve

from rcbif.systems import SUBSTEPS, System, flow_map

BLOWUP = 1e3
FD_DELTA = 1e-5  # the step of the central differences of the Jacobian, as a fraction of the reach


@dataclass
class ReferenceMap:
    systems: list[System]
    weights: list[float]
    dt: float
    substeps: int = SUBSTEPS
    reach: float = 1.0  # the scale of the training data, for the classifier
    training_series: np.ndarray | None = None
    blowup: float = BLOWUP  # a state beyond this is treated as escaped

    @property
    def size(self) -> int:
        return 3

    def apply(self, u: np.ndarray, eps: float, w_cl=None) -> np.ndarray:
        u = np.asarray(u, float)
        out = np.zeros_like(u)
        for system, w in zip(self.systems, self.weights):
            if w != 0.0:
                out += w * flow_map(system, eps * u, self.dt, self.substeps)
        return out

    def tangent(self, u: np.ndarray, M: np.ndarray, eps: float, w_cl=None) -> tuple[np.ndarray, np.ndarray]:
        """(U_eps(u), D U_eps(u) M), the Jacobian by central differences of the map itself.

        The step is ``FD_DELTA * reach``; the seven evaluations go through
        :meth:`apply` as one stack, so the gain and the mixture are differentiated
        with the map. Against the variational equation integrated with the map's
        own steps, the Lyapunov exponents agree to 1e-10 for difference steps
        between 1e-3 and 1e-5 (experiment log, 2026-09-26).
        """
        u = np.asarray(u, float).reshape(3)
        d = FD_DELTA * float(self.reach)
        probes = np.concatenate([u[None, :], u + d * np.eye(3), u - d * np.eye(3)])
        images = self.apply(probes, eps)
        jac = (images[1:4] - images[4:7]).T / (2.0 * d)
        return images[0], jac @ np.asarray(M, float)

    def readout(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(states, float)

    def matrix(self, eps: float):
        return None

    def rollout(self, eps: float, starts: np.ndarray, steps: int) -> dict:
        """Same contract as ClosedLoop.rollout; a state that leaves |x| or |z| < BLOWUP is set to NaN."""
        states = np.array(starts, float, copy=True)
        if states.ndim == 1:
            states = states[None, :]
        observations = np.full((steps, states.shape[0], 3), np.nan)
        alive = np.ones(states.shape[0], bool)
        diverged_at = -1  # the first step at which any start ran away
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(steps):
                observations[t, alive] = states[alive]
                states[alive] = self.apply(states[alive], eps)
                blown = (
                    ~np.all(np.isfinite(states), axis=1)
                    | (np.abs(states[:, 0]) > BLOWUP)
                    | (np.abs(states[:, 2]) > BLOWUP)
                )
                if diverged_at < 0 and np.any(blown & alive):
                    diverged_at = t
                alive &= ~blown
                states[~alive] = np.nan
                if not alive.any():
                    break
        return {"observations": observations, "final_states": states, "diverged_at": diverged_at}

    def equilibrium_seeds(self, eps: float) -> list[np.ndarray]:
        """Seeds for the fixed points of U_eps: the origin and the flows' equilibria, pulled back by 1/eps."""
        seeds = [np.zeros(3)]
        for system in self.systems:
            for v in system.equilibria().values():
                seeds.append(np.asarray(v, float))
                if eps > 0.0:
                    seeds.append(np.asarray(v, float) / eps)
        return seeds

    def fixed_points(self, eps: float, seeds: list[np.ndarray], merge_tol: float = 1e-6) -> list[dict]:
        """Solve U_eps(u) = u from every seed (fsolve), keep the distinct finite solutions."""
        found: list[dict] = []
        for seed in seeds:
            sol, info, ier, _ = fsolve(
                lambda u: self.apply(u, eps) - u, np.asarray(seed, float), full_output=True, xtol=1e-13
            )
            if not np.all(np.isfinite(sol)) or np.max(np.abs(sol)) > BLOWUP:
                continue
            if float(np.max(np.abs(info["fvec"]))) > 1e-8:  # judged by the residual, not by fsolve's flag
                continue
            if any(np.linalg.norm(sol - f["state"]) < merge_tol for f in found):
                continue
            _, J = self.tangent(sol, np.eye(3), eps)
            mu = np.linalg.eigvals(J)
            found.append(
                {
                    "state": sol,
                    "readout": sol,
                    "multipliers": mu,
                    "max_modulus": float(np.abs(mu).max()),
                    "saturation": 0.0,
                }
            )
        return found

    def describe(self) -> dict:
        return {
            "systems": [s.describe() for s in self.systems],
            "weights": list(self.weights),
            "dt": self.dt,
            "substeps": self.substeps,
            "reach": self.reach,
        }
