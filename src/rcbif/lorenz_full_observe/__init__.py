"""Fig. 1 -- the Lorenz system fully observed (configs/lorenz_full_observe/).

setup        the conventions of a run, read from its configs
train_point  the training-point model: the records at one rho and the readout fitted on them
pred_point   one prediction point: the gain, the target and the gain's reference (the line is that of
             :mod:`rcbif.lorenz_route.pred_point`, with x, y and z observed)
tables       what only this group writes: the table of the training records, the names in raw/branches.npz
run          what scripts/run.py runs: one sweep, the sweeps over reservoir seeds, and the line at a few rho with the
             separatrix method's branches kept whole

The reading of a point (the names of the fixed points, the separatrix method), the line, the events of a sweep and its tables
are those of :mod:`rcbif.lorenz_route`.
"""

from rcbif.lorenz_full_observe.run import KINDS  # noqa: F401
