"""The target as a map with the closed loop's interface, so that measure_point reads the target as it reads a model: its
time-dt map U(u) = phi_dt(u), whose Jacobian is taken by central differences. Its fixed points are the flow's equilibria, from
their closed forms (:meth:`rcbif.systems.System.equilibria`); nothing is solved for them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rcbif.analysis import MERGE_TOL
from rcbif.systems import SUBSTEPS, System, flow_map

FD_DELTA = 1e-5  # the step of the central differences of the Jacobian, as a fraction of the reach
# the reach given to a target that is read for its exponents only (no data to take it from): FD_DELTA x this is the step
LYAPUNOV_REACH = 40.0
# a state of the target beyond this has run away: a guard against overflow, not the divergence rule (multistart.left_target)
BLOWUP = 1e3


@dataclass
class ReferenceMap:
    system: System
    dt: float
    substeps: int = SUBSTEPS
    reach: float = 1.0  # the scale of the training data, for the classifier
    training_series: np.ndarray | None = None  # the data the target is read from: their centre (target_box.data_centre)
    # a state has run away beyond this: in |x| or |z| in rollout, in any coordinate in fixed_points (an equilibrium left
    # out) and in rcbif.analysis.lyapunov_spectrum (the run is invalid)
    blowup: float = BLOWUP

    @property
    def size(self) -> int:
        return 3

    def apply(self, u: np.ndarray) -> np.ndarray:
        """phi_dt(u)."""
        return flow_map(self.system, np.asarray(u, float), self.dt, self.substeps)

    def tangent(self, u: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(U(u), D U(u) M), the Jacobian by central differences of the map, step ``FD_DELTA * reach`` (the seven evaluations as
        one stack through :meth:`apply`)."""
        u = np.asarray(u, float).reshape(3)
        d = FD_DELTA * float(self.reach)
        probes = np.concatenate([u[None, :], u + d * np.eye(3), u - d * np.eye(3)])
        images = self.apply(probes)
        jac = (images[1:4] - images[4:7]).T / (2.0 * d)
        return images[0], jac @ np.asarray(M, float)

    def readout(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(states, float)

    def rollout(self, starts: np.ndarray, steps: int) -> dict:
        """Iterate the map from a stack of states (or one).

        Returns ``observations`` (steps x n_starts x 3): the state *before* each update, as a closed loop's rollout reads out
        its state (:func:`rcbif.closed_loop._rollout`); ``final_states``; and ``diverged_at``, the first step at which a start
        ran away (-1 when none did). Unlike a closed loop's, the stack does not stop there: a start that runs away -- a state
        not finite, or beyond ``blowup`` in |x| or |z| -- is set to NaN and stays NaN, its later observations are NaN, and the
        others go on (``observations`` keeps all ``steps`` rows; the rows after every start has run away are NaN).
        """
        states = np.array(starts, float, copy=True)
        if states.ndim == 1:
            states = states[None, :]
        observations = np.full((steps, states.shape[0], 3), np.nan)
        alive = np.ones(states.shape[0], bool)
        diverged_at = -1  # the first step at which any start ran away
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(steps):
                observations[t, alive] = states[alive]
                states[alive] = self.apply(states[alive])
                blown = (
                    ~np.all(np.isfinite(states), axis=1)
                    | (np.abs(states[:, 0]) > self.blowup)
                    | (np.abs(states[:, 2]) > self.blowup)
                )
                if diverged_at < 0 and np.any(blown & alive):
                    diverged_at = t
                alive &= ~blown
                states[~alive] = np.nan
                if not alive.any():
                    break
        return {"observations": observations, "final_states": states, "diverged_at": diverged_at}

    def fixed_points(self, merge_tol: float = MERGE_TOL) -> list[dict]:
        """The fixed points of U: the flow's equilibria (two closer than ``merge_tol`` are one; one beyond ``blowup`` is left
        out), each with the multipliers of U there."""
        found: list[dict] = []
        for v in self.system.equilibria().values():
            sol = np.asarray(v, float)
            if np.max(np.abs(sol)) > self.blowup:
                continue
            if any(np.linalg.norm(sol - f["state"]) < merge_tol for f in found):
                continue
            _, J = self.tangent(sol, np.eye(3))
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
