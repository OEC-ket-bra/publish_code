# rcbif

Code and data behind the paper *"How far can reservoir computing predict routes to chaos?"* (working title).

A reservoir computer is trained on a few time series of a parametrised dynamical system, each at one parameter value, and run as a closed loop. The closed-loop models of these training points are combined as an affine mixture -- two training points give a line, three a plane -- or one model's feedback is scaled by a gain, and the result is swept along its parameter; the bifurcations of the target appear along the sweep although no parameter of the target was given to the model. Every number quoted in the paper is produced by the scripts in this repository and stored under `outputs/<experiment>/metrics/`.

| figure | system | observed | models swept |
| --- | --- | --- | --- |
| Fig. 1 | Lorenz (sigma = 10, beta = 8/3), rho | x, y, z | the records at rho = 10 and 20 mixed along rho (line); the rho = 20 model at feedback gain eps; both over 20 reservoir seeds; the control with a random input layer, the same runs |
| Fig. 2 | Rossler (b = 0.2), the (a, c) plane | x, y, z | the three vertex models of the triangle TA = (0.12, 2), (0.35, 2), (0.12, 7) mixed with barycentric weights (plane); the control with a random input layer (its readout has a ridge of 1e-14: without one the control's training-point models leave two of the three training orbits in closed loop; the anchored reservoir has none) |
| Fig. 3 | Lorenz, rho | x only | the models at rho = 25 and 30 mixed along rho (line), and the same pair over 50 reservoir seeds |

## Quick start

```sh
pip install -e ".[plot]"
python scripts/run.py configs/lorenz_full_observe/line.json truth       # Fig. 1: the target  (about 20 min with 12 processes)
python scripts/run.py configs/lorenz_full_observe/line.json line        # Fig. 1: the line    (about 10 min)
python scripts/run.py configs/lorenz_partial_observe/pair.json pair     # Fig. 3              (about 8 min)
python scripts/plot_lorenz_full.py && python scripts/plot_partial_line.py    # figures/lorenz_full_observe/fig1_line.png, figures/lorenz_partial_observe/pair/partial_line.png
```

Each command rewrites the tables of its run under `outputs/`; compare them with the committed ones (`git diff outputs/`). Fig. 2 is the longest (the target's plane takes about 2 h); every run is listed below. `--workers N` sets the number of processes (by default the machine's CPUs; the tables do not depend on it).

## What is where

The configurations are grouped by figure. Each `configs/<group>/` holds the settings its experiments share -- `data.json` (the target and its sampling), `rc.json` (the reservoir's hyperparameters, the records it is trained on and the readout; `rc_random.json` the control with a random input layer), `classifier.json` (the measurement of a point: windows, section, the classifier's thresholds and gates) -- and one JSON per experiment, whose `runs` name what is run and with which RC file. `python scripts/run.py configs/<group>/<experiment>.json <run>` writes `outputs/<group>/<run>/`; the figures go to `figures/<group>/`.

| group | experiment: runs | committed |
| --- | --- | --- |
| `lorenz_full_observe` (Fig. 1) | `line`: `line`, `line_random`, `truth`; `gain`: `gain`, `gain_random`; `seeds`: `seeds`, `seeds_random` (over reservoir seeds, each seed laid out as Fig. 1 runs in `<run>/s<kk>/<line or gain>/`) | `metrics/` (not the seeds' `s<kk>/`) |
| `rossler_full_observe` (Fig. 2) | `plane`: `plane_truth`, `plane_mixture`, `plane_mixture_random`, `sections_plane_truth`, `sections_plane_mixture`, `sections_plane_mixture_random`; `zero_hopf`: `zh_truth`, `zh_rc`, `zh_rc_fixed_points`; `bifurcation_curves` | `metrics/` |
| `lorenz_partial_observe` (Fig. 3) | `pair`: `pair`, `pair_random`; `seeds`: `seeds`, `seeds_random` (over reservoir seeds, each seed laid out as a pair run in `<run>/s<kk>/`) | `metrics/` (not the seeds' `s<kk>/`) |

`outputs/smoke/` (`--smoke`), `outputs/inspect/` (`--seed`, `--input-scale`) and `outputs/explore/` are never committed. A figure of one run goes to `figures/<group>/<run>/`, a figure that joins several runs to `figures/<group>/`.

```text
configs/<group>/    data.json, rc.json (rc_random.json), classifier.json, and one JSON per experiment with its runs
scripts/run.py      runs an experiment from a config (data only)
scripts/plot_*.py, gif_*.py   the figures, from the committed metrics (and raw/ for the orbits of the animations)
scripts/check_gates.py        recomputes the two lambda_1 gates
src/rcbif/
  systems.py        Lorenz and Rossler: vector fields, Jacobians, equilibria; the time-dt map (fixed-step DOP853)
  configuration_reservoir.py  the reservoir from the hyperparameters of a config: A_0, slow-spectrum preshaping, the anchored or random input layer
  run_reservoir.py  driving the reservoir with a series, the least-squares readout; the reach and the starts read off the training rows
  closed_loop.py    the trained reservoir on its own output: one readout at a gain eps (CloopEps), the affine combination of readouts (CloopMix)
  multistart.py     measure_point: the one measurement of a point from many starts (fixed points, orbits, attractors, ranking, the long-transient test)
  analysis.py       the one Newton (fixed points; fold, Hopf and Zero-Hopf points by their augmented systems), the parts of its
                    seeds, pseudo-arclength continuation of a branch of fixed points, the one Benettin routine
  classify.py       the settings of classifier.json (windows, thresholds), the Poincare section at the maxima of one coordinate, the period counter, the orbit label
  reference_map.py  the target's time-dt map with the same interface as a loop (its exponents and fixed points)
  lorenz_full_observe/     Fig. 1, rossler_full_observe/  Fig. 2, lorenz_partial_observe/  Fig. 3: one package per figure, named as its
                    configs, one module per role --
      setup.py        the conventions of a run, read from its configs
      train_point.py  the training-point model: the record(s) at one parameter value and the readout fitted on them (Fig. 3: its
                      prediction checks and whether it reproduces its training point)
      pred_point.py   one prediction point: the model there (the line, the gain, the triangle's mixture, or the target), read by measure_point
      events.py       the events of a sweep (Fig. 1: origin, pitchfork, Hopf, homoclinic; Fig. 3: Hopf, the end of chaos, the route's class)
      separatrix.py   Fig. 1: the two branches of the origin's unstable manifold
      return_map.py   Fig. 2: the section (-y at the minima of y) and the kind of the first-return map; Fig. 3: the map of the |x| maxima
      curves.py, continuation.py   Fig. 2: the target's analytic curves and the census crossings; the mixture's own fixed points followed along c
      tables.py       Figs. 1 and 3: the tables a run writes
      run.py          what scripts/run.py runs
  io.py             the configuration of a run (load_run) and its grids, output directories and their tables, provenance (config snapshot, git commit and trees, environment)
outputs/<group>/<run>/metrics/   committed: config_snapshot.json and the tables
outputs/<group>/<run>/raw/       not tracked: reservoirs, readouts, orbits
```

Every `metrics/` directory holds `config_snapshot.json`: the configuration, the git commit the run started at and the git hashes of `src/`, `configs/` and `scripts/run.py` there (they name the code that made the tables by its content), the environment (Python, NumPy, SciPy, the platform, the CPU, the BLAS), and what the run derived (the conventions, the readouts' solves). The tables:

* `lorenz_full` runs (Fig. 1): `points.csv` (one row per grid point: the rank-1 label and its exponents, `fixed_point_class` -- the name of the rank-1 fixed point --, the counts, `reach`), `fixed_points.csv` (every fixed point: name, stability, readout, the leading multipliers `mu1_re`, `mu1_im`), `maxima.csv` (the z maxima of the rank-1 attractor), `root_locus.csv` (the moving eigenvalues), `separatrix.csv`, `events.json` (`origin_stable`, the runs of grid points where the origin is stable; `origin_losses`, every loss of its stability and how -- for a pitchfork, where the pair was judged, its size and its asymmetry --; `pitchfork` and `pitchfork_asymmetry`; the Hopf points; `homoclinic_+`, `homoclinic_-` (between which grid points the origin's unstable branch towards larger / smaller x starts to go over to the other side: no change of side at the maxima of z below, at least one above) and `homoclinic` (the intervals of either); `branch_chaos_+`, `branch_chaos_-` (the first grid point at which that branch no longer comes to rest on C+- but keeps changing side with a positive largest Lyapunov exponent: the onset of the chaotic attractor read off the origin's unstable manifold); the label and `fixed_point_class` at every grid point); for the line and the gain also `spectrum.csv` (the reservoir's eigenvalues, flagged where the closed loop moves them; for the random control, the closed loop's eigenvalues at each training point's model, flagged outside the disc of A_0, and `root_locus.csv` the eigenvalues outside that disc at every point) and `records.csv` (the records the models are trained on, the warm-up rows flagged). Of a `seeds` run of `lorenz_full_observe`: `seeds.csv` (one row per seed and sweep: the events, with where the origin is stable, how it loses stability, the pitchfork and its pair's asymmetry, the readouts' ranks), `seeds.json` (the same with the label of every grid point and the readouts' solves), `summary.json` (each event over the seeds).
* `rossler_plane` runs (Fig. 2): `plane.csv` (one row per point: label, exponents, counts, the census of P1 and P2, for the mixture the weights and the moving eigenvalues); for the mixture `spectrum.csv` (the reservoir's eigenvalues flagged where the closed loop moves them; for the random control, the closed loop's eigenvalues at each vertex model, flagged outside the disc of A_0). `rossler_sections`: `sections.csv` (the section of every chaotic point -- -y at the local minima of y, that is on the plane dy/dt = x + a y = 0 through both equilibria, crossed in the direction of Barrio's section; Barrio's own plane x = x_P2 is grazed by the orbit coming back from its excursion in z, so that its first-return map jumps; an orbit with more than one minimum per 10 steps is not turning and has none --: the number of minima, the extrema count of the first-return map -- the turning points of its bin medians that stand out of the map's thickness and of 1 % of its range --, the map's gap and thickness, and its kind: 1 extremum spiral, 2 screw, 3 or more funnel; banded when gappy, scattered when too thick to be a curve). `rossler_curves`: `curves.json`. `rossler_fixed_points`: `fixed_points.csv` (the mixture's branch of fixed points along c in every column a, one row per point of the continuation), `bifurcations.csv` (its fold and Hopf points, each solved by Newton on its augmented system: the point, the multipliers there, the residual), `events.json` (per column the Hopf points, the fold and why the branch ended; the Zero-Hopf point, solved the same way in (a, c)).
* `pair` runs (Fig. 3): `points.csv` (one row per grid point: the rank-1 label, how many starts, how many diverged / saturated, how many attractors), `attractors.csv` (one row per attractor: rank, label, exponents, period, how many orbits landed on it and from where), `maxima.csv`, `fixed_points.csv`, `root_locus.csv`, `truth.csv`, `spectrum.csv`, `train_point_models.csv/json` (the two training-point models: whether each reproduces its training point, and the quantities the verdict is made of -- the label, size and exponents of its closed loop, read at the sweep's grid point there, against the target's, and the valid prediction times), `events.json` (the Hopf points, the end of chaos, the route and its class). Of a `seeds` run: `routes.csv/json` (every seed: the verdicts of its training-point models, the Hopf points, the end of chaos and the label right below it, the route and its class), `train_point_models.csv` (every seed's two training-point models: the verdict and the quantities it is made of), `summary.json` (the seeds of each class; the seeds whose two training-point models both reproduce their training points; the share of class A over all seeds and over those; the Hopf points and the end of chaos over the seeds).
