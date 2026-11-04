# rcbif

Code and data behind the paper *"How far can reservoir computing predict routes to chaos?"* (working title).

A reservoir computer is trained on a few time series of a parametrised dynamical system, each at one parameter value, and run as a closed loop. The closed-loop models of the samples are combined as an affine mixture (Method 1 of the paper) -- two samples give a line, three a plane -- and the mixture is swept along its parameter; the bifurcations of the target appear along the sweep although no parameter of the target was given to the model. Every number quoted in the paper is produced by the scripts in this repository and stored under `outputs/<experiment>/metrics/`.

This repository currently holds the partial-observation experiment (Lorenz observed through `x` alone, Sec. V of the paper). The full-observation experiments (Lorenz, Rossler) are added in the same layout.

## Install

```sh
python -m venv .venv && . .venv/bin/activate      # or your environment of choice
pip install -e .                                   # numpy, scipy
pip install -e ".[plot]"                           # + matplotlib, Pillow, for the figure scripts
```

Python 3.11 or newer. Everything is deterministic given the seeds in the configuration files.

## Reproduce

One experiment = one configuration file = one command (the data); the figures are drawn afterwards from the committed metrics by separate scripts that recompute nothing.

| command | what it does | figure |
|---|---|---|
| `python scripts/run.py configs/lorenz_x_pair.json` | the two single models of the pair (rho = 25, 30), then their mixture swept along rho(s) from 1 to 36 (step 0.25) with every detail of the bifurcation diagram: labels, exponents, maxima, fixed points, root locus, the target | `python scripts/plot_partial_line.py` (the paper's figure), `python scripts/gif_partial_line.py` (the animated sweep) |
| `python scripts/run.py configs/lorenz_x_seeds.json` | the same pair over reservoir seeds 0-19 (the reservoir matrix and the direction of the input layer change, nothing else): the route of every seed and its class, the success rate | `python scripts/plot_seed_routes.py` |
| `python scripts/run.py configs/lorenz_x_models.json` | one single model at every rho of the line (28 values), with its reproduction checks | -- (the table `models.csv`) |
| `python scripts/run.py configs/lorenz_x_pairs.json` | every pair of successful single models of the previous run, swept on the 0.5 grid: the events of each pair (requires `lorenz_x_models`) | -- (the table `pairs.csv`) |

Add `--smoke` to run a handful of grid points (or two seeds) into `outputs/<experiment>-smoke/` and check the pipeline in minutes; `--workers N` overrides the number of processes in the configuration. The pair run takes about 15 minutes on 16 cores, the seed study about 10 minutes on 20.

## The measurement protocol

The same conventions serve every experiment; the configuration files only state them.

* **Target and series.** Lorenz with sigma = 10, beta = 8/3. Every time series is an orbit of the time-dt map of the flow (`systems.py`: SciPy's DOP853 at two fixed steps per dt = 0.02, error control off). The attractor record starts from (1, 1, 1) after 400 time units; in the fixed-point regime the record is the pair of transients from (1, 1, 1) and (-1, -1, 1) with nothing discarded. Only `x` is observed, in physical units.
* **Reservoir.** N = 300, a symmetric random matrix scaled to spectral radius 0.5 whose two largest eigenvalues are replaced by the pair e^{+-i pi/32} (slow-spectrum preshaping, `preshape.py`); the input layer lies in the 3-D invariant subspace of that pair and the next eigenvector, with column norm 1 (the input strength) and a bias of 0.01. Training moves exactly three eigenvalues of the closed loop (the root locus).
* **Training.** Teacher forcing with a warm-up of 1000 steps (attractor record) or 100 (transients), 2000 training rows, least-squares readout with no ridge and no intercept (`readout.py`).
* **The mixture.** Two single models Phi_A, Phi_B (the closed-loop one-step maps) are combined as (1 - s) Phi_A + s Phi_B and labelled by rho(s) = rho_A + s (rho_B - rho_A) (`mixing.py`).
* **The measurement at one grid point** (`sweep.measure_point`, the same for every model that is swept). (1) *Fixed points*: damped Newton from a set of seeds -- the origin of state space, the linearised guess, a few training states, the target's equilibria pulled back through the readout and the states reached by listening to their observation, and points along the observation axis out to five times the reach; each is named (the equilibrium it stands for, within 15 % of the target's x) and its multipliers recorded. (2) *Orbits*: one batched rollout of 6000 steps (the last 4500 read) from the training starts (8 states evenly spaced over the two models' training states) and from +-1e-3 along every unstable direction of every unsaturated fixed point, so coexisting attractors are found rather than assumed away. A tail is *diverged* (not finite, or farther than 10 reaches from the data's centre) or *saturated* (more than half the units at tanh's rails) and set aside. (3) *Attractors*: the remaining tails are grouped by a Chamfer distance; one representative per group is read -- a *fixed point* when the tail is a point, or small or shrinking with a stable fixed point found by Newton from its end; otherwise, once the tail has settled, a Lyapunov run and the classifier on the maxima of x (`classify.py`: chaotic / period-k up to 8 / torus / unresolved); a tail that has not settled is followed for further windows (up to 16, i.e. 1920 time units) before it is read, and one that has still not settled after that is recorded as *unresolved* rather than classified. The groups are ranked -- those reached from the training starts first, then by complexity -- and the grid point's label is the **rank-1** attractor's; the others are coexisting attractors and stay in the table. The exponent gates scale with the constant `LAMBDA1_GATE` = 0.903649, the target's lambda_1 at rho = 28 by the same Lyapunov routine (`scripts/check_gates.py` recomputes it).
* **Exponents.** One Benettin routine (`analysis.lyapunov_spectrum`: the orbit first, then QR along it, the first 200 steps left out) over 4000 steps for the closed loop, the mixture and the target alike (the target's Jacobian by central differences of the map).
* **The sweep.** The grid is walked away from the samples, down from rho_A and up from rho_A; a direction can stop at the first grid point outside [rho_A, rho_B] where nothing bounded is left (every orbit diverged), and nothing beyond it is computed (`line.sweep_pair`; the figure's run does not stop, the seed study does).
* **Events.** The Hopf points of C+ and C- are where the tracked fixed point's complex pair crosses |mu| = 1 (linear interpolation between grid points). The *end of chaos*, going down from rho_A, is the lowest grid point at which a chaotic attractor still exists, rank 1 or coexisting (the next grid point down has none). The route of a mixture along decreasing rho(s) is the run-length encoding of the rank-1 label, classed against the target's route (`routes.py`: A chaos -> Hopf -> stable C+-, ...).
* **Target reference values.** The chaotic attractor exists down to rho = 24.06, the subcritical Hopf of C+- is at rho = 24.7368, the homoclinic explosion at 13.926, the pitchfork at 1.

## What is where

```
configs/            one JSON file per experiment: reservoir, records, windows, the pair / seeds / rho list, the grid
scripts/run.py      runs an experiment from a config (data only)
scripts/plot_partial_line.py   the paper's partial-observation figure from outputs/lorenz_x_pair/metrics/
scripts/gif_partial_line.py    the animated sweep (one frame per grid point) from the metrics and raw/sweep.npz
scripts/plot_seed_routes.py    the strip of routes of the seed study
scripts/plot_style.py          colours, legend box, readers of the committed tables
src/rcbif/
  systems.py        Lorenz and Rossler: vector fields, Jacobians, equilibria; the time-dt map (fixed-step DOP853)
  reservoir.py      the Erdos-Renyi / symmetric reservoir and the analytic and random input layers (full observation)
  preshape.py       the slow-spectrum-preshaped reservoir, its invariant input subspace, driving and the readout
  readout.py        driving, the least-squares readout, the closed loop W_cl = A + W_in W_out
  mixing.py         the affine combination of closed-loop models (Loop): rollouts, exponents, Newton, seeds
  analysis.py       spectra, Newton fixed points, Jacobians, the one Benettin routine
  classify.py       the Poincare section at the maxima of one coordinate, the period counter, the orbit label
  windows.py        the measurement budgets of a rollout
  reference_map.py  the target's time-dt map with the same Map interface (its exponents and fixed points)
  lorenz_x.py       the x-only conventions: records, the target's events and exponents, the reading of an x tail
  single.py         one single model at one rho: training, prediction checks, the loop's reading, fixed points
  line.py           the mixture of two models along rho(s): the measurement per grid point, the sweep, the events
  routes.py         the route of a mixture along decreasing rho(s) and its class
  io.py             configurations, output directories, provenance (config snapshot, git commit, versions)
outputs/<experiment>/metrics/   committed: config_snapshot.json and the tables below
outputs/<experiment>/raw/       not tracked: the reservoir (net.npz), the readouts (models.npz), the orbits (sweep.npz)
tests/test_basic.py             fast checks (python tests/test_basic.py)
```

Tables of a `pair` run: `single_models.csv/json` (the two models' checks), `points.csv` (one row per grid point: the rank-1 label, how many starts, how many diverged / saturated, how many attractors), `attractors.csv` (one row per attractor and grid point: rank, label, the three exponents, period, how many orbits landed on it and from where), `maxima.csv` (the |x| maxima on the rank-1 and rank-2 attractors, and the target's), `fixed_points.csv` (every fixed point found: x, which equilibrium it stands for, stability, multipliers), `root_locus.csv` (the three moving eigenvalues per grid point), `truth.csv` (the target's exponents), `spectrum.csv` (the eigenvalues of A), `events.json` (Hopf points, end of chaos, route class, M_A, M_B). Of a `seeds` run: `routes.csv/json` (per seed: the single models' checks, the events, the route and its class), `summary.json` (the classes and the success rate). Of a `models` run: `models.csv/json`. Of a `pairs` run: `pairs.csv/json`.
