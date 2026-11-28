"""Fig. 3, one prediction point: a model at one rho, read by the one procedure of the Lorenz route
(:func:`rcbif.lorenz_route.point.read_point`: the fixed points and their names, the attractors, the two branches of the origin's
unstable manifold). The loop reads out x alone; everything else is as in Fig. 1.

* the line (:func:`measure_line`): the models of two training points rho_A, rho_B mixed as (1 - s) Phi_A + s Phi_B
  (:class:`rcbif.closed_loop.CloopMix`), read at rho(s) = rho_A + s (rho_B - rho_A);
* the target (:func:`measure_truth`): the same procedure on its time-dt map, from states of its record;
* the maxima of |x| on an orbit (:func:`abs_x_maxima`): what the bifurcation diagram of a loop that reads out x is drawn over (the
  two wings fold onto each other).
"""

from __future__ import annotations

import numpy as np

from rcbif import multistart
from rcbif.classify import section
from rcbif.closed_loop import CloopMix
from rcbif.lorenz_partial_observe.setup import Setup
from rcbif.lorenz_route.point import read_point, read_target
from rcbif.run_reservoir import even_rows, listen_seed
from rcbif.systems import integrate, stable_equilibria


def abs_x_maxima(tail):
    """The maxima of |x| along an orbit (x is its first coordinate), refined as every section of the repository
    (:func:`rcbif.classify.section`); none for no orbit."""
    if tail is None:
        return np.zeros(0, np.float32)
    return section(np.abs(np.asarray(tail, float)[:, :1]), 0)[0].astype(np.float32)


def measure_line(setup: Setup, res, WA, WB, rA, rB, rho, starts, reach, T):
    """The mixture (1 - s) Phi_A + s Phi_B at rho(s) = rho, from ``starts`` (training states of the two). Newton starts from the
    origin of state space, four of the starts, and the states the reservoir reaches by listening to the x of each of the target's
    equilibria at rho (a constant input, for the record's warm-up length). An orbit has left the target outside the bounds of
    the target's record at rho (:func:`target_bounds`). Orbits also start from the states the reservoir reaches by listening to
    the x of each of the target's stable equilibria at rho."""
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
    return read_point(setup, loop, starts, seeds, rho=rho, bounds=target_bounds(setup, rho), eq_starts=eq_starts)


def target_bounds(setup: Setup, rho):
    """Where a model of the target has left it at rho: outside the box of the x of the target's records at rho -- its own record
    and one from each of ``target_starts`` (Fig. 1's four), the record's length each, the rows after the warm-up --, widened by
    ``target_margin`` (:class:`rcbif.multistart.TargetBounds`). Below the onset of chaos one record settles on one of C+-: alone,
    its box would hold neither the other nor the origin, nor the loop the origin's unstable manifold makes (the separatrix method)."""
    n = setup.warm + setup.rows
    us = [setup.record(rho, n)]
    us += [integrate(setup.system(rho), np.asarray(s, float), n, setup.dt, substeps=setup.substeps) for s in setup.target_starts]
    return multistart.TargetBounds([u[setup.warm :, :1] for u in us], setup.th.target_margin)


def measure_truth(setup: Setup, rho):
    """The target at rho, from ``n_starts`` states of its record from the record's start (warm-up and training rows, nothing
    discarded: the transient gives the reach where the target settles on a fixed point)."""
    return read_target(setup, setup.system(rho), setup.record(rho, setup.warm + setup.rows))
