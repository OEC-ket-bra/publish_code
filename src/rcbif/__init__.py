"""rcbif -- bifurcation prediction by reservoir computing: the experiments behind the paper.

systems          Lorenz and Rossler: vector fields, Jacobians, equilibria; the time-dt map (fixed-step DOP853) behind every series
configuration_reservoir  the reservoir from its hyperparameters: A_0 (random matrix or Erdos-Renyi), slow-spectrum preshaping,
                 the anchored or random input layer (build_reservoir, Reservoir)
run_reservoir    driving the reservoir with a series (and with an equilibrium: the seed of Newton), the least-squares readout,
                 the saturation of a state; the reach and the starts read off the training rows
closed_loop      the trained reservoir on its own output: one readout at a feedback gain (CloopEps), the affine combination of
                 readouts (CloopMix): the training-point model, the line and the plane between training points
multistart       measure_point: the one measurement of a point from many starts (fixed points, orbits, attractors, ranking, long transients)
analysis         the one Newton (fixed points; fold, Hopf and Zero-Hopf points by their augmented systems), the continuation
                 of a branch of fixed points, the one Benettin routine for Lyapunov exponents
classify         the settings of classifier.json (windows, thresholds), the Poincare section at the maxima of one coordinate,
                 the period counter, the orbit label
reference_map    the target's time-dt map with the same Map interface (its exponents; its fixed points are its equilibria)
lorenz_full      Fig. 1: the fully observed Lorenz conventions, the line, the gain, the target, and the events of a sweep
rossler_ac       Fig. 2: the Rossler conventions, records and the readout of one point
rossler_plane    Fig. 2: the (a, c) plane, the triangle's mixture, the sections (minima of y) and extrema counts, the curves
lorenz_x         Fig. 3: the x-only Lorenz conventions: the record, the target's events and exponents, the return map of an x series
train_point      Fig. 3: the training-point model at one rho: training, prediction checks, and whether it reproduces its point
line             Fig. 3: the mixture of two models along rho(s): the measurement per grid point, the sweep, the events
routes           Fig. 3: the route of a mixture along decreasing rho(s) and its class
experiments      what scripts/run.py runs, one module per group of configurations
io               configurations and their grids, output directories and their tables, provenance
"""

__version__ = "0.1.0"
