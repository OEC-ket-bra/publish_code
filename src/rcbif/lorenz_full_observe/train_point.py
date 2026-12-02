"""Fig. 1, the training-point model: the records of the target at one rho (one orbit from each start of rc.json, warm-up + rows
samples each, nothing discarded) and the readout fitted on them (one least-squares fit over the rows of all records, each
driven from the zero state).
"""

from __future__ import annotations

import numpy as np

from rcbif.lorenz_full_observe.setup import Setup
from rcbif.lorenz_route.train_point import TrainedModel
from rcbif.run_reservoir import drive, fit
from rcbif.systems import integrate


def records(setup: Setup, system):
    """One orbit of ``system`` from each start of rc.json, warm-up + rows samples, nothing discarded: the target's records at a
    training point (``setup.system(rho)``), or those of the gain's reference read as the target is."""
    return [
        integrate(system, np.asarray(s, float), setup.warm + setup.rows, setup.dt, substeps=setup.substeps)
        for s in setup.starts
    ]


def train(setup: Setup, res, rho):
    """The model at rho: every record driven from the zero state, the first ``warm`` rows washing it out, one least-squares fit
    over the (state, next sample) pairs of all records (:func:`rcbif.run_reservoir.fit`). Returns the
    :class:`rcbif.lorenz_route.train_point.TrainedModel`: W_out, the fit's NRMSE, the training states, the samples they predict
    and what the least-squares solve kept."""
    train_rows = slice(setup.warm, setup.warm + setup.rows)
    pairs = [(drive(res, u)[train_rows], u[train_rows]) for u in records(setup, setup.system(rho))]
    return TrainedModel(*fit(pairs, setup.ridge, setup.rcond))
