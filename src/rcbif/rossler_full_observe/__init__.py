"""Fig. 2 -- the Rossler (a, c) plane, fully observed (configs/rossler_full_observe/).

setup         the conventions of a run, read from its configs; the target's record at one (a, c) and its lambda_1 (the gate)
train_point   the training-point models: the readout fitted on a record, the triangle's three models and their mixture
pred_point    one prediction point: the target or the mixture, read by measure_point, the same way for every model
return_map    the section of a chaotic point (-y at the minima of y) and the kind of its first-return map
curves        the target's analytic bifurcation curves, and the Hopf crossings of a plane run's census
continuation  the mixture's own fixed points followed along c: its Hopf curve, fold and Zero-Hopf point
tables        what the group writes: the tables and arrays of its runs, and where a run finds the plane run it reads
run           what scripts/run.py runs: the plane, the sections, the curves, the fixed points
"""

from rcbif.rossler_full_observe.run import KINDS  # noqa: F401
