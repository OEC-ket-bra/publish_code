"""Fig. 1, one prediction point: a model or the target at one value of the sweep variable, read by
:func:`rcbif.lorenz_route.point.read_point` the same way for every model (the fixed points and their names, the attractors,
the two branches of the origin's unstable manifold).

* the line: :func:`rcbif.lorenz_route.pred_point.measure_line`, the models of two training points mixed along rho, with x, y
  and z observed;
* the gain (:func:`measure_gain`): the model of one training point with its feedback scaled,
  s -> tanh((A + eps W_in W_out) s + b) (:class:`rcbif.closed_loop.CloopEps`);
* the target (:func:`measure_truth`): the same reading on its time-dt map, from states of its records;
* the reference of the gain (:func:`measure_reference`): the Lorenz system at the gain's training point plus kappa E, the Euler
  field E(u) = u, kappa = ln(eps) / dt (:class:`rcbif.systems.LorenzEuler`), read as the target is.

A model is held to ``bounds`` (:class:`rcbif.target_box.Box`), the box of its run, made from the target's run over the line's
range of rho; the gain, whose sweep variable the target does not have, takes the line's box (``box_rho`` in its config).
"""

from __future__ import annotations

import numpy as np

from rcbif.closed_loop import CloopEps
from rcbif.lorenz_full_observe.setup import N_OBSERVED, Setup
from rcbif.lorenz_full_observe.train_point import records
from rcbif.lorenz_route.point import read_point, read_target
from rcbif.lorenz_route.pred_point import newton_seeds
from rcbif.multistart import even_rows
from rcbif.systems import LorenzEuler


def measure_gain(setup: Setup, res, model, rho_train, eps, bounds):
    """The model of one training point (``model`` at ``rho_train``, :class:`rcbif.lorenz_route.train_point.TrainedModel`) at
    the feedback gain ``eps``, from ``n_starts`` of its training states; Newton and the further starts as on the line
    (:func:`rcbif.lorenz_route.pred_point.newton_seeds`), with the target at the training point (the gain is not a variable
    of the target). Returns the reading and the root locus at eps: the eigenvalues training moves of A + eps W_in W_out, the
    loop's own closed-loop matrix."""
    loop = CloopEps(
        w_res=res.A,
        w_in=res.W_in,
        bias=res.b,
        w_out=model.w_out,
        dt=setup.dt,
        training_states=model.training_states,
        training_series=model.training_series,
        eps=float(eps),
    )
    starts = even_rows(loop.training_states, setup.n_starts)
    seeds, eq_starts = newton_seeds(setup, res, rho_train, starts, N_OBSERVED)
    out = read_point(setup, loop, starts, seeds, bounds=bounds, eq_starts=eq_starts)
    moving_eigs = res.moving_eigs(eps * model.w_out)
    return out, moving_eigs


def read_records(setup: Setup, system):
    """``system`` read as the target is (:func:`rcbif.lorenz_route.point.read_target`): from ``n_starts`` states of its
    records (:func:`rcbif.lorenz_full_observe.train_point.records`: one from each start of rc.json, of the training records'
    length), the rows after the warm-up, of every record."""
    U = np.vstack([u[setup.warm :] for u in records(setup, system)])
    return read_target(setup, system, U)


def measure_truth(setup: Setup, rho):
    """The target at rho, from its records (:func:`read_records`)."""
    return read_records(setup, setup.system(rho))


def reference_system(setup: Setup, rho, eps):
    """The reference of the gain at eps: the Lorenz system at the training point rho plus kappa E, kappa = ln(eps) / dt."""
    return LorenzEuler(sigma=setup.sigma, rho=float(rho), beta=setup.beta, kappa=float(np.log(eps)) / setup.dt)


def measure_reference(setup: Setup, rho, eps):
    """The reference of the gain at eps (:func:`reference_system`), read as the target is, from its own records: from the
    training records' starts, of their length (:func:`read_records`)."""
    return read_records(setup, reference_system(setup, rho, eps))
