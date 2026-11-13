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
lorenz_full_observe     Fig. 1: the Lorenz system fully observed
rossler_full_observe    Fig. 2: the Rossler (a, c) plane, fully observed
lorenz_partial_observe  Fig. 3: the Lorenz system observed through x alone
                 each a package named as its configs, one module per role: setup (the conventions of a run), train_point (the
                 training-point model), pred_point (one prediction point, read by measure_point), events (the events of a sweep),
                 the figure's own tools (separatrix; return_map, curves, continuation; return_map), tables (what a run writes), run
                 (what scripts/run.py runs)
io               configurations and their grids (and the crossings read between neighbouring grid points), output directories and their tables, provenance
"""

__version__ = "0.1.0"
