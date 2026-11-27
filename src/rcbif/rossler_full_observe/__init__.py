"""Fig. 2 -- the Rossler (a, c) plane, fully observed (configs/rossler_full_observe/).

setup         the conventions of a run, read from its configs
train_point   the training-point model: the record at one (a, c) and the readout fitted on it
pred_point    one prediction point: the target or the mixture of the triangle's three models, read by the one procedure
return_map    the section of a chaotic point (-y at the minima of y) and the kind of its first-return map
curves        the target's analytic bifurcation curves, and the Hopf crossings of a plane run's census
continuation  the mixture's own fixed points followed along c: its Hopf curve, fold and Zero-Hopf point
tables        the vertices' records (records.csv)
run           what scripts/run.py runs: the plane, the sections, the curves, the fixed points
"""

from rcbif.rossler_full_observe.run import KINDS  # noqa: F401
