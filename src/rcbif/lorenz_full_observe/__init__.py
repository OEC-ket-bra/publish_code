"""Fig. 1 -- the Lorenz system fully observed (configs/lorenz_full_observe/).

setup        the conventions of a run, read from its configs
train_point  the training-point model: the records at one rho and the readout fitted on them
pred_point   one prediction point: the line, the gain or the target, read by the one procedure
tables       the table of the training records
run          what scripts/run.py runs: one sweep, the sweeps over reservoir seeds, and the line at a few rho with the
             separatrix method's branches kept whole

The reading of a point (the names of the fixed points, the separatrix method), the events of a sweep and its tables are those of
:mod:`rcbif.lorenz_route`.
"""

from rcbif.lorenz_full_observe.run import KINDS  # noqa: F401
