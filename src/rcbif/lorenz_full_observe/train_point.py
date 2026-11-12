"""Fig. 1, the training-point model: the records of the target at one rho (one orbit from each start of rc.json, warm-up + rows
samples each, nothing discarded) and the readout fitted on them (one least-squares fit over the rows of all records, each driven
from the zero state).
"""

from __future__ import annotations

import numpy as np

from rcbif.lorenz_full_observe.setup import Setup
from rcbif.run_reservoir import drive, fit
from rcbif.systems import integrate


def records(setup: Setup, rho):
    """One orbit per start, warm-up + rows samples, nothing discarded."""
    return [
        integrate(setup.system(rho), np.asarray(s, float), setup.warm + setup.rows, setup.dt, substeps=setup.substeps)
        for s in setup.starts
    ]


def train(setup: Setup, res, rho):
    """The readout at rho: every record driven from the zero state, the first ``warm`` rows washing it out, one least-squares fit over
    the (state, next sample) pairs of all records. Returns W_out, the fit's NRMSE, the training states, the samples they predict and
    what the least-squares solve kept (:func:`rcbif.run_reservoir.fit`)."""
    train_rows = slice(setup.warm, setup.warm + setup.rows)
    pairs = [(drive(res, u)[train_rows], u[train_rows]) for u in records(setup, rho)]
    return fit(pairs, setup.ridge, setup.rcond)
