"""Fig. 3 -- the Lorenz system observed through x alone (configs/lorenz_partial_observe/).

setup        the conventions of a run, read from its configs, and the target's records and exponents
train_point  the training-point model at one rho: training, prediction checks, and whether it reproduces its training point
routes       the class of a route: how the chaos between the training points ends going down, and how far up it is carried
tables       the tables only Fig. 3 writes: the records, the training-point models, the verdicts and classes of a seed study
run          what scripts/run.py runs: one sweep, and the sweeps over reservoir seeds

The prediction point is the line of :mod:`rcbif.lorenz_route.pred_point` with x alone observed; its target is Fig. 1's
(lorenz_full_observe/truth), and its diagram is drawn over the maxima of |x| (:func:`rcbif.lorenz_route.point.abs_x_maxima`).
The reading of a point (the names of the fixed points, the separatrix method), the events of a sweep and its tables are those
of :mod:`rcbif.lorenz_route`, as in Fig. 1.
"""

from rcbif.lorenz_partial_observe.run import KINDS  # noqa: F401
