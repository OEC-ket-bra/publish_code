"""Fig. 1 -- the Lorenz system fully observed (configs/lorenz_full_observe/).

setup        the conventions of a run, read from its configs
train_point  the training-point model: the records at one rho and the readout fitted on them
pred_point   one prediction point: the line, the gain or the target, read by the one procedure
separatrix   the two branches of the origin's unstable manifold at a point
events       the events of a sweep (pitchfork, Hopf, homoclinic explosion, chaos)
tables       the tables a sweep and a seed study write
run          what scripts/run.py runs: one sweep, and the sweeps over reservoir seeds
"""

from rcbif.lorenz_full_observe.run import KINDS  # noqa: F401
