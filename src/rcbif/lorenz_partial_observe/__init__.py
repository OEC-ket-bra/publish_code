"""Fig. 3 -- the Lorenz system observed through x alone (configs/lorenz_partial_observe/).

setup        the conventions of a run, read from its configs, and the target at a rho
train_point  the training-point model at one rho: training, prediction checks, and whether it reproduces its training point
pred_point   one prediction point: the mixture of the two models at rho(s), read by the one procedure; the walk over the grid
return_map   the return map of the |x| maxima and its distance from the target's
events       the events of a sweep (Hopf points, the end of chaos) and the class of its route
tables       the tables a pair run and a seed study write
run          what scripts/run.py runs: the pair, and the pair over reservoir seeds
"""

from rcbif.lorenz_partial_observe.run import KINDS  # noqa: F401
