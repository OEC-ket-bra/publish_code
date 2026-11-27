"""Fig. 1, one prediction point: a model at one value of the sweep variable, read by the one procedure of the Lorenz route
(:func:`rcbif.lorenz_route.point.read_point`: the fixed points and their names, the attractors, the two branches of the origin's
unstable manifold).

* the line (:func:`measure_line`): the models of two training points rho_A, rho_B mixed as (1 - s) Phi_A + s Phi_B
  (:class:`rcbif.closed_loop.CloopMix`), read at rho(s) = rho_A + s (rho_B - rho_A);
* the gain (:func:`measure_gain`): the model of one training point with its feedback scaled, s -> tanh((A + eps W_in W_out) s + b)
  (:class:`rcbif.closed_loop.CloopEps`);
* the target (:func:`measure_truth`): the same procedure on its time-dt map, from states of its records.
"""

from __future__ import annotations

import numpy as np

from rcbif import analysis, multistart
from rcbif.closed_loop import CloopMix
from rcbif.lorenz_full_observe.setup import Setup
from rcbif.lorenz_full_observe.train_point import records
from rcbif.lorenz_route.point import read_point, read_target
from rcbif.run_reservoir import even_rows, listen_seed
from rcbif.systems import stable_equilibria


def target_bounds(setup: Setup, rho):
    """Where a model of the target has left it at rho: outside the box of the target's own records at rho (the training records'
    starts and lengths, the rows after the warm-up), widened by ``target_margin`` (:class:`rcbif.multistart.TargetBounds`)."""
    return multistart.TargetBounds([u[setup.warm :] for u in records(setup, rho)], setup.th.target_margin)


def measure_gain(setup: Setup, loop, rho_train):
    """The model of one training point (``rho_train``) at its feedback gain (``loop.eps``), from ``n_starts`` of its training
    states. Newton starts from the origin of state space, the linearised guess and four of the starts. The gain has no value of
    the target to set it against: an orbit has left the target outside the bounds of the training point's records."""
    starts = even_rows(loop.training_states, setup.n_starts)
    seeds = [np.zeros(loop.size), analysis.linear_seed(loop.matrix(), loop.bias)]
    seeds += list(even_rows(starts, min(4, len(starts))))
    return read_point(setup, loop, starts, seeds, bounds=target_bounds(setup, rho_train))


def measure_line(setup: Setup, res, WA, WB, rA, rB, rho, starts, reach, T):
    """The mixture (1 - s) Phi_A + s Phi_B at rho(s) = rho, from ``starts`` (training states of the two). Newton starts from the
    origin of state space, four of the starts, and the states the reservoir reaches by listening to each of the target's
    equilibria at rho (a constant input, for the records' warm-up length). An orbit has left the target outside the bounds of
    the target's records at rho (:func:`target_bounds`). Orbits also start from the states the reservoir reaches by listening to
    each of the target's stable equilibria at rho."""
    s = (rho - rA) / (rB - rA)
    loop = CloopMix(
        res,
        [WA, WB],
        [1.0 - s, s],
        dt=setup.dt,
        reach=reach,
        training_series=T,
    )
    seeds = [np.zeros(loop.size)]
    seeds += list(even_rows(starts, min(4, len(starts))))
    seeds += [listen_seed(res, v, setup.warm) for v in setup.system(rho).equilibria().values()]
    eq_starts = [listen_seed(res, v, setup.warm) for v in stable_equilibria(setup.system(rho))]
    return read_point(setup, loop, starts, seeds, rho=rho, bounds=target_bounds(setup, rho), eq_starts=eq_starts)


def measure_truth(setup: Setup, rho):
    """The target at rho, from ``n_starts`` states of its records (the rows after the warm-up, of every record)."""
    U = np.vstack([u[setup.warm :] for u in records(setup, rho)])
    return read_target(setup, setup.system(rho), U)
