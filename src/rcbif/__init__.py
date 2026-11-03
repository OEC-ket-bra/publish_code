"""rcbif -- bifurcation prediction by reservoir computing: the experiments behind the paper.

    systems          Lorenz and Rossler: vector fields, Jacobians, equilibria; the time-dt map (fixed-step DOP853) behind every series
    reservoir        the Erdos-Renyi / symmetric reservoir and the analytic and random input layers (full observation)
    preshape         the slow-spectrum-preshaped reservoir and its invariant input subspace (partial observation)
    readout          driving, the least-squares readout, the closed loop W_cl = A + W_in W_out
    mixing           the affine combination of closed-loop models (Method 1): the line and the plane between samples
    analysis         spectra, Newton fixed points, Jacobians, the one Benettin routine for Lyapunov exponents
    classify         the Poincare section at the maxima of one coordinate, the period counter, the orbit label
    windows          the measurement budgets of a rollout
    reference_map    the target's time-dt map with the same Map interface (its exponents and fixed points)
    lorenz_x         the x-only Lorenz conventions: records, the target's events and exponents, the reading of an x tail
    single           one single model at one rho (training, prediction checks, the loop's reading, fixed points)
    line             the mixture of two models along rho(s): the measurement per grid point, the sweep, the events
    routes           the route of a mixture along decreasing rho(s) and its class
    io               configurations, output directories, provenance
"""

__version__ = "0.1.0"
