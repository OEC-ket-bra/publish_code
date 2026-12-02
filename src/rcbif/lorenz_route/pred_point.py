"""The Lorenz route, one prediction point of a model of the Lorenz system, the same in both groups:

* :func:`newton_seeds` -- where Newton starts from at a point whose target is the Lorenz system at a rho, and the further
  starts of the orbits there;
* :func:`measure_line` -- the line: the models of two training points rho_A, rho_B mixed as (1 - s) Phi_A + s Phi_B
  (:class:`rcbif.closed_loop.CloopMix`), read at rho(s) = rho_A + s (rho_B - rho_A) by
  :func:`rcbif.lorenz_route.point.read_point`, and its root locus there.

A loop reads out the first ``n_observed`` coordinates of (x, y, z): all three in lorenz_full_observe (Fig. 1), x alone in
lorenz_partial_observe (Fig. 3).
"""

from __future__ import annotations

import numpy as np

from rcbif.classify import reach_of
from rcbif.closed_loop import CloopMix
from rcbif.lorenz_route.point import read_point
from rcbif.multistart import even_rows
from rcbif.run_reservoir import listen_seed
from rcbif.systems import stable_equilibria

# Newton also starts from this many of a point's rollout starts, evenly spread over them: a few states on the training
# attractor, besides the origin of state space and the states that stand for the target's equilibria
NEWTON_STARTS = 4


def newton_seeds(setup, res, rho, starts, n_observed):
    """Where Newton starts from at a point whose target is the Lorenz system at ``rho``: the origin of state space, a few of
    the rollout ``starts`` (:data:`NEWTON_STARTS`), and the states the reservoir ``res`` reaches by listening to the observed
    coordinates of each of the target's equilibria at rho (a constant input, for the records' warm-up length); and the
    orbits' further starts: the states it reaches by listening to each of the target's stable equilibria there. Returns
    (Newton's starts, the further starts)."""
    seeds = [np.zeros(res.A.shape[0])]
    seeds += list(even_rows(starts, min(NEWTON_STARTS, len(starts))))
    seeds += [listen_seed(res, v[:n_observed], setup.warm) for v in setup.system(rho).equilibria().values()]
    eq_starts = [listen_seed(res, v[:n_observed], setup.warm) for v in stable_equilibria(setup.system(rho))]
    return seeds, eq_starts


def measure_line(setup, res, model_a, model_b, rho_a, rho_b, rho, bounds, n_observed):
    """The line at ``rho``: the mixture (1 - s) Phi_A + s Phi_B, s = (rho - rho_A) / (rho_B - rho_A), of the training-point
    models ``model_a`` at ``rho_a`` and ``model_b`` at ``rho_b`` (:class:`rcbif.lorenz_route.train_point.TrainedModel`), read
    from ``setup.n_starts`` rows of the training states of the two, with Newton's starts and the further starts of
    :func:`newton_seeds` at rho, and held to ``bounds`` (:class:`rcbif.target_box.Box`). Its reach is the larger of the two
    models' (the extent of the samples each was fitted to).

    Returns the reading (:func:`rcbif.lorenz_route.point.read_point`) and the root locus at rho: the eigenvalues training moves
    of A + W_in ((1 - s) W_A + s W_B) (:meth:`rcbif.configuration_reservoir.Reservoir.moving_eigs`) -- the closed-loop matrix
    of the mixed readout, not the Jacobian of the mixture, which sums the two models' tanh."""
    states = np.vstack([model_a.training_states, model_b.training_states])
    starts = even_rows(states, setup.n_starts)
    reach = max(reach_of(model_a.training_series), reach_of(model_b.training_series))
    s = (rho - rho_a) / (rho_b - rho_a)
    loop = CloopMix(res, [model_a.w_out, model_b.w_out], [1.0 - s, s], dt=setup.dt, reach=reach)
    seeds, eq_starts = newton_seeds(setup, res, rho, starts, n_observed)
    out = read_point(setup, loop, starts, seeds, rho=rho, bounds=bounds, eq_starts=eq_starts)
    moving_eigs = res.moving_eigs((1.0 - s) * model_a.w_out + s * model_b.w_out)
    return out, moving_eigs
