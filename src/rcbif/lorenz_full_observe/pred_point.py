"""Fig. 1, one prediction point: a model at one value of the sweep variable, read by the one procedure of the Lorenz route
(:func:`rcbif.lorenz_route.point.read_point`: the fixed points and their names, the attractors, the two branches of the origin's
unstable manifold).

* the line (:func:`measure_line`): the models of two training points rho_A, rho_B mixed as (1 - s) Phi_A + s Phi_B
  (:class:`rcbif.closed_loop.CloopMix`), read at rho(s) = rho_A + s (rho_B - rho_A);
* the gain (:func:`measure_gain`): the model of one training point with its feedback scaled, s -> tanh((A + eps W_in W_out) s + b)
  (:class:`rcbif.closed_loop.CloopEps`);
* the target (:func:`measure_truth`): the same procedure on its time-dt map, from states of its records;
* the reference of the gain (:func:`measure_reference`): the Lorenz system at the gain's training point plus kappa E, the Euler
  field E(u) = u, kappa = ln(eps) / dt (:class:`rcbif.systems.LorenzEuler`), read as the target is.

A model is held to ``bounds`` (:class:`rcbif.target_box.Box`), the box of its run: the line's from the target's run, the gain's
from its training records.
"""

from __future__ import annotations

import numpy as np

from rcbif.closed_loop import CloopMix
from rcbif.lorenz_full_observe.setup import Setup
from rcbif.lorenz_full_observe.train_point import records
from rcbif.lorenz_route.point import read_point, read_target
from rcbif.run_reservoir import even_rows, listen_seed
from rcbif.systems import LorenzEuler, integrate, stable_equilibria


def target_seeds(setup: Setup, res, rho, starts):
    """Where Newton starts from at a point whose target is the Lorenz system at ``rho``: the origin of state space, four of the
    starts, and the states the reservoir reaches by listening to each of the target's equilibria at rho (a constant input, for
    the records' warm-up length); and the orbits' further starts: the states it reaches by listening to each of the target's
    stable equilibria there."""
    seeds = [np.zeros(res.A.shape[0])]
    seeds += list(even_rows(starts, min(4, len(starts))))
    seeds += [listen_seed(res, v, setup.warm) for v in setup.system(rho).equilibria().values()]
    eq_starts = [listen_seed(res, v, setup.warm) for v in stable_equilibria(setup.system(rho))]
    return seeds, eq_starts


def measure_gain(setup: Setup, res, loop, rho_train, bounds):
    """The model of one training point (``rho_train``) at its feedback gain (``loop.eps``), from ``n_starts`` of its training
    states; Newton and the further starts as on the line (:func:`target_seeds`), with the target at the training point (the gain
    is not a variable of the target)."""
    starts = even_rows(loop.training_states, setup.n_starts)
    seeds, eq_starts = target_seeds(setup, res, rho_train, starts)
    return read_point(setup, loop, starts, seeds, bounds=bounds, eq_starts=eq_starts)


def measure_line(setup: Setup, res, WA, WB, rA, rB, rho, starts, reach, T, bounds):
    """The mixture (1 - s) Phi_A + s Phi_B at rho(s) = rho, from ``starts`` (training states of the two); Newton and the further
    starts from :func:`target_seeds` at rho."""
    s = (rho - rA) / (rB - rA)
    loop = CloopMix(
        res,
        [WA, WB],
        [1.0 - s, s],
        dt=setup.dt,
        reach=reach,
        training_series=T,
    )
    seeds, eq_starts = target_seeds(setup, res, rho, starts)
    return read_point(setup, loop, starts, seeds, rho=rho, bounds=bounds, eq_starts=eq_starts)


def measure_truth(setup: Setup, rho):
    """The target at rho, from ``n_starts`` states of its records (the rows after the warm-up, of every record)."""
    U = np.vstack([u[setup.warm :] for u in records(setup, rho)])
    return read_target(setup, setup.system(rho), U)


def reference_system(setup: Setup, rho, eps):
    """The reference of the gain at eps: the Lorenz system at the training point rho plus kappa E, kappa = ln(eps) / dt."""
    return LorenzEuler(sigma=setup.sigma, rho=float(rho), beta=setup.beta, kappa=float(np.log(eps)) / setup.dt)


def measure_reference(setup: Setup, rho, eps):
    """The reference of the gain at eps (:func:`reference_system`), read as the target is (:func:`measure_truth`): from
    ``n_starts`` states of its own records -- from the training records' starts, of their length, the rows after the warm-up."""
    system = reference_system(setup, rho, eps)
    n = setup.warm + setup.rows
    U = np.vstack(
        [
            integrate(system, np.asarray(s, float), n, setup.dt, substeps=setup.substeps)[setup.warm :]
            for s in setup.starts
        ]
    )
    return read_target(setup, system, U)
