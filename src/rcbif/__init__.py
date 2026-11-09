"""rcbif -- bifurcation prediction by reservoir computing: the experiments behind the paper.

systems          Lorenz and Rossler: vector fields, Jacobians, equilibria; the time-dt map (fixed-step DOP853) behind every series
reservoir        the common symmetric reservoir A_0, the full-observation input layer (and its random control), Reservoir
preshape         the slow-spectrum-preshaped reservoir and its invariant input subspace (partial observation, Fig. 3)
readout          driving, the least-squares readout, the closed loop of one readout at a feedback gain (ClosedLoop)
mixing           the affine combination of closed-loop models (Loop): the line and the plane between samples
sweep            measure_point: the one measurement of a point (fixed points, orbits, attractors, ranking, long transients)
analysis         Newton fixed points, Jacobians, the one Benettin routine for Lyapunov exponents
classify         the Poincare section at the maxima of one coordinate, the period counter, the orbit label
windows          the measurement budgets of a rollout
reference_map    the target's time-dt map with the same Map interface (its exponents and fixed points)
lorenz_full      Fig. 1: the fully observed Lorenz conventions, the line, the gain, the target, and the events of a sweep
rossler_ac       Fig. 2: the Rossler conventions, records and the readout of one point
rossler_plane    Fig. 2: the (a, c) plane and paths, the triangle's mixture, sections and extrema counts, the bifurcation curves
lorenz_x         Fig. 3: the x-only Lorenz conventions: records, the target's events and exponents, the reading of an x tail
single           Fig. 3: one single model at one rho (training, prediction checks, the loop's reading, fixed points)
line             Fig. 3: the mixture of two models along rho(s): the measurement per grid point, the sweep, the events
routes           Fig. 3: the route of a mixture along decreasing rho(s) and its class
experiments      what scripts/run.py runs, one module per group of configurations
io               configurations, output directories, provenance
"""

__version__ = "0.1.0"
