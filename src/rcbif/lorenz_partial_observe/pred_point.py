"""Fig. 3, one prediction point: a model at one rho, read by the one procedure of the Lorenz route
(:func:`rcbif.lorenz_route.point.read_point`: the fixed points and their names, the attractors, the two branches of the origin's
unstable manifold). The loop reads out x alone; everything else is as in Fig. 1.

* the line (:func:`measure_line`): the models of two training points rho_A, rho_B mixed as (1 - s) Phi_A + s Phi_B
  (:class:`rcbif.closed_loop.CloopMix`), read at rho(s) = rho_A + s (rho_B - rho_A); the target it is set against is Fig. 1's
  (lorenz_full_observe/truth), its diagram drawn over the maxima of |x| (:func:`rcbif.lorenz_route.point.abs_x_maxima`).
"""

from __future__ import annotations

import numpy as np

from rcbif.closed_loop import CloopMix
from rcbif.lorenz_partial_observe.setup import Setup
from rcbif.lorenz_route.point import read_point
from rcbif.run_reservoir import even_rows, listen_seed
from rcbif.systems import stable_equilibria


def measure_line(setup: Setup, res, WA, WB, rA, rB, rho, starts, reach, T, bounds):
    """The mixture (1 - s) Phi_A + s Phi_B at rho(s) = rho, from ``starts`` (training states of the two). Newton starts from the
    origin of state space, four of the starts, and the states the reservoir reaches by listening to the x of each of the target's
    equilibria at rho (a constant input, for the record's warm-up length). Orbits also start from the states the reservoir
    reaches by listening to the x of each of the target's stable equilibria at rho. The model is held to ``bounds``
    (:class:`rcbif.target_box.Box`: the x of Fig. 1's target over the line's grid)."""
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
    seeds += [listen_seed(res, v[:1], setup.warm) for v in setup.system(rho).equilibria().values()]
    eq_starts = [listen_seed(res, v[:1], setup.warm) for v in stable_equilibria(setup.system(rho))]
    return read_point(setup, loop, starts, seeds, rho=rho, bounds=bounds, eq_starts=eq_starts)
