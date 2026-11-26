# rcbif

Code and data behind the paper *"How far can reservoir computing predict routes to chaos?"* (working title).

A reservoir computer is trained on a few time series of a parametrised dynamical system, each at one parameter value, and run as a closed loop. The closed-loop models of these training points are combined as an affine mixture -- two training points give a line, three a plane -- or one model's feedback is scaled by a gain, and the result is swept along its parameter; the bifurcations of the target appear along the sweep although no parameter of the target was given to the model. Every number quoted in the paper is produced by the scripts in this repository and stored under `outputs/<experiment>/metrics/`.

| figure | system | observed | models swept |
| --- | --- | --- | --- |
| Fig. 1 | Lorenz (sigma = 10, beta = 8/3), rho | x, y, z | the records at rho = 10 and 20 mixed along rho (line); the rho = 20 model at feedback gain eps; both over 20 reservoir seeds; the baseline with a random input layer, the same runs |
| Fig. 2 | Rossler (b = 0.2), the (a, c) plane | x, y, z | the three vertex models of the triangle TA = (0.12, 2), (0.35, 2), (0.12, 7) mixed with barycentric weights (plane); the baseline with a random input layer (its readout has a ridge of 1e-14: without one the baseline's training-point models leave two of the three training orbits in closed loop; the anchored reservoir has none) |
| Fig. 3 | Lorenz, rho | x only | the models at rho = 25 and 30 mixed along rho (line); the same over 50 reservoir seeds; the baseline with a random input layer and no preshaping, the same runs |

## Quick start

```sh
pip install -e ".[plot]"
python scripts/run.py configs/lorenz_full_observe/line.json truth       # Fig. 1: the target  (about 20 min with 12 processes)
python scripts/run.py configs/lorenz_full_observe/line.json line        # Fig. 1: the line    (about 10 min)
python scripts/plot_lorenz_route.py                                      # figures/lorenz_full_observe/fig1_line.png
python scripts/run.py configs/lorenz_partial_observe/line.json truth    # Fig. 3: the target  (about 5 min with 28 processes)
python scripts/run.py configs/lorenz_partial_observe/line.json line     # Fig. 3: the line    (about 4 min)
python scripts/plot_lorenz_route.py --line lorenz_partial_observe/line --gain none --truth lorenz_partial_observe/truth --out lorenz_partial_observe --prefix fig3    # figures/lorenz_partial_observe/fig3_line.png
```

Each command rewrites the tables of its run under `outputs/`; compare them with the committed ones (`git diff outputs/`). Fig. 2 is the longest (the target's plane takes about 2 h); every run is listed below. `--workers N` sets the number of processes (by default the machine's CPUs; the tables do not depend on it).

## What is where

The configurations are grouped by figure. Each `configs/<group>/` holds the settings its experiments share -- `data.json` (the target and its sampling), `rc.json` (the reservoir's hyperparameters, the records it is trained on and the readout; `rc_random.json` the baseline with a random input layer), `classifier.json` (the measurement of a point: windows, section, the classifier's thresholds and gates) -- and one JSON per experiment, whose `runs` name what is run and with which RC file. `python scripts/run.py configs/<group>/<experiment>.json <run>` writes `outputs/<group>/<run>/`; the figures go to `figures/<group>/`.

| group | experiment: runs | committed |
| --- | --- | --- |
| `lorenz_full_observe` (Fig. 1) | `line`: `line`, `line_random`, `truth`; `gain`: `gain`, `gain_random`; `seeds`: `seeds`, `seeds_random` (over reservoir seeds, each seed laid out as Fig. 1 runs in `<run>/s<kk>/<line or gain>/`) | `metrics/` (not the seeds' `s<kk>/`) |
| `rossler_full_observe` (Fig. 2) | `plane`: `plane_truth`, `plane_mixture`, `plane_mixture_random`, `sections_plane_truth`, `sections_plane_mixture`, `sections_plane_mixture_random`; `zero_hopf`: `zh_truth`, `zh_rc`, `zh_rc_fixed_points`; `bifurcation_curves` | `metrics/` |
| `lorenz_partial_observe` (Fig. 3) | `line`: `line`, `line_random`, `truth`; `seeds`: `seeds`, `seeds_random` (over reservoir seeds, each seed laid out as a Fig. 3 run in `<run>/s<kk>/line/`) | `metrics/` (not the seeds' `s<kk>/`) |

`outputs/smoke/` (`--smoke`) and `outputs/explore/` are never committed. The figures of a group go to `figures/<group>/`.

```text
configs/<group>/    data.json, rc.json (rc_random.json), classifier.json, and one JSON per experiment with its runs
scripts/run.py      runs an experiment from a config (data only)
scripts/plot_*.py, gif_*.py   the figures, from the committed metrics (and raw/ for the orbits of the animations): one script per figure
scripts/plotting/             what the figure scripts share: files.py (where the tables and the figures are, the readers), style.py (how a
                              label looks), lorenz.py (what the figures of Figs. 1 and 3 read off a run, the target's reference values),
                              rossler.py (the labels of Fig. 2)
scripts/check_gates.py        recomputes the two lambda_1 gates
src/rcbif/
  systems.py        Lorenz and Rossler: vector fields, Jacobians, equilibria; the time-dt map (fixed-step DOP853)
  configuration_reservoir.py  the reservoir from the hyperparameters of a config: A_0, slow-spectrum preshaping, the anchored or random input layer
  run_reservoir.py  driving the reservoir with a series, the least-squares readout; the reach and the starts read off the training rows
  closed_loop.py    the trained reservoir on its own output: one readout at a gain eps (CloopEps), the affine combination of readouts (CloopMix)
  multistart.py     measure_point: the one measurement of a point from many starts (fixed points, orbits, attractors, ranking, the long-transient test)
  analysis.py       the one Newton (fixed points; fold, Hopf and Zero-Hopf points by their augmented systems), the parts of its
                    seeds, pseudo-arclength continuation of a branch of fixed points, the one Benettin routine, where a multiplier crosses the unit circle along a sweep
  classify.py       the settings of classifier.json (windows, thresholds), the Poincare section at the maxima of one coordinate, the period counter, the orbit label
  reference_map.py  the target's time-dt map with the same interface as a loop (its exponents and fixed points)
  lorenz_route/     the Lorenz route as Figs. 1 and 3 read it, whatever is observed --
      names.py        the names of the fixed points from their readouts: the origin, on the z axis, the mirror pair C+- (a mirror pair
                      within the range of the target's own C+- at the same rho), other
      separatrix.py   the two branches of the origin's unstable manifold
      point.py        one point of a sweep read by measure_point, with where the orbits that leave each unstable fixed point go; the reading as a row
      events.py       the events of a sweep: where the origin is stable and how it loses stability (pitchfork), the homoclinic explosion, the
                      Hopf points and their kind, the onset of chaos
      tables.py       the tables of a sweep, the rows and the summary of a seed study
  lorenz_full_observe/     Fig. 1, rossler_full_observe/  Fig. 2, lorenz_partial_observe/  Fig. 3: one package per figure, named as its
                    configs, one module per role --
      setup.py        the conventions of a run, read from its configs
      train_point.py  the training-point model: the record(s) at one parameter value and the readout fitted on them (Fig. 3: its
                      prediction checks and whether it reproduces its training point)
      pred_point.py   one prediction point: the model there (the line, the gain, the triangle's mixture, or the target), read by measure_point
      routes.py       Fig. 3: the class of a sweep's route (where the chaos ends below the training points, what follows it, how far up it is carried)
      return_map.py   Fig. 2: the section (-y at the minima of y) and the kind of the first-return map
      curves.py, continuation.py   Fig. 2: the target's analytic curves and the census crossings; the mixture's own fixed points followed along c
      tables.py       Figs. 1 and 3: the tables only that figure writes (the training records; the training-point models, the routes of a seed study)
      run.py          what scripts/run.py runs
  io.py             the configuration of a run (load_run) and its grids, output directories and their tables, the configuration snapshot
outputs/<group>/<run>/metrics/   committed: config_snapshot.json and the tables
outputs/<group>/<run>/raw/       not tracked: orbits (the rank-1 attractor at every grid point; Fig. 2: the ends of the orbits, the sections)
```

Every `metrics/` directory holds `config_snapshot.json`: the configuration and what the run derived (the conventions, the readouts' solves). The committed tables were made with Python 3.13.7, NumPy 2.4.1 and SciPy 1.17.0 (OpenBLAS 0.3.30), one BLAS thread per process. The tables:

* `lorenz_full` runs (Fig. 1): `points.csv` (one row per grid point: the rank-1 label and its exponents, `fixed_point_class` -- the name of the rank-1 fixed point --, `labels` -- the labels of all its attractors in rank order --, the counts, `reach`), `fixed_points.csv` (every fixed point: name -- `origin`, `z-axis`, `mirror pair` (C+-: one whose mirror image, (-x, -y, z), is another fixed point and, along rho, whose every coordinate lies within `target_pair_fraction` = 0.5 of the same coordinate of the target's own C+- there; a model can have other mirror pairs), `other` --, stability, readout, the leading multipliers `mu1_re`, `mu1_im`; for an unstable one `leads_to`, the labels of the attractors reached by the orbits started along its unstable directions, and `cycle_around`, whether one of them is a periodic orbit around it), `maxima.csv` (the z maxima of the rank-1 attractor), `root_locus.csv` (the moving eigenvalues), `separatrix.csv`, `events.json` (`origin_stable`, the runs of grid points where the origin is stable; `origin_losses`, every loss of its stability and how -- for a pitchfork, where the pair was judged, its size and its asymmetry --; `pitchfork` and `pitchfork_asymmetry`; the Hopf points `hopf_C+`, `hopf_C-` and the kind of each, `hopf_C+_kind`, `hopf_C-_kind` (read on the unstable side of the crossing from `leads_to`, at the first grid point at which the orbits that leave the fixed point have settled -- `hopf_C+_kind_x`, `hopf_C-_kind_x`; next to the crossing the fixed point is so weakly unstable that they hardly move while they are followed --: `supercritical` when they settle on a periodic orbit around it, `subcritical` otherwise, `undetermined` when there is no such grid point; no criticality is computed); `homoclinic_+`, `homoclinic_-` (between which grid points the origin's unstable branch towards larger / smaller x starts to go over to the other side: no change of side at the maxima of z below, at least one above; a branch is read only while it stays with the target -- from the first sample the sweep's divergence rule puts outside it has diverged and is read nowhere) and `homoclinic` (the intervals of either); `branch_chaos_+`, `branch_chaos_-` (the first grid point at which that branch no longer comes to rest on C+- but keeps changing side with a positive largest Lyapunov exponent: the onset of the chaotic attractor read off the origin's unstable manifold); the label and `fixed_point_class` at every grid point); for the line and the gain also `spectrum.csv` (the reservoir's eigenvalues, flagged where the closed loop moves them; for the random baseline, the closed loop's eigenvalues at each training point's model, flagged outside the disc of A_0, and `root_locus.csv` the eigenvalues outside that disc at every point) and `records.csv` (the records the models are trained on, the warm-up rows flagged). Of a `seeds` run of `lorenz_full_observe`: `seeds.csv` (one row per seed and sweep: the events, with where the origin is stable, how it loses stability, the pitchfork and its pair's asymmetry, the Hopf points and their kinds, the readouts' ranks), `seeds.json` (the same with the label of every grid point and the readouts' solves), `summary.json` (each event over the seeds).
* `rossler_plane` runs (Fig. 2): `plane.csv` (one row per point: label, exponents, counts, the census of P1 and P2, for the mixture the weights and the moving eigenvalues); for the mixture `spectrum.csv` (the reservoir's eigenvalues flagged where the closed loop moves them; for the random baseline, the closed loop's eigenvalues at each vertex model, flagged outside the disc of A_0). `rossler_sections`: `sections.csv` (the section of every chaotic point -- -y at the local minima of y, that is on the plane dy/dt = x + a y = 0 through both equilibria, crossed in the direction of Barrio's section; Barrio's own plane x = x_P2 is grazed by the orbit coming back from its excursion in z, so that its first-return map jumps; an orbit with more than one minimum per 10 steps is not turning and has none --: the number of minima, the extrema count of the first-return map -- the turning points of its bin medians that stand out of the map's thickness and of 1 % of its range --, the map's gap and thickness, and its kind: 1 extremum spiral, 2 screw, 3 or more funnel; banded when gappy, scattered when too thick to be a curve). `rossler_curves`: `curves.json`. `rossler_fixed_points`: `fixed_points.csv` (the mixture's branch of fixed points along c in every column a, one row per point of the continuation), `bifurcations.csv` (its fold and Hopf points, each solved by Newton on its augmented system: the point, the multipliers there, the residual), `events.json` (per column the Hopf points, the fold and why the branch ended; the Zero-Hopf point, solved the same way in (a, c)).
* `lorenz_partial` runs (Fig. 3): the tables of a `lorenz_full` run but `records.csv`, read the same way (`maxima.csv` holds the |x| maxima of the rank-1 attractor; a fixed point is named from the x it reads out: the origin, the mirror pair C+-, other); for the line also `train_point_models.csv/json` (the two training-point models: whether each reproduces its training point, and the quantities the verdict is made of -- the label, size and exponents of its closed loop, read at the sweep's grid point there, against the target's, and the valid prediction times) and, in `events.json`, the route: `route` (the rank-1 labels along decreasing rho), `route_class`, `route_description` and `route_flags` (the class, and what it is made of: whether the chaos holds between the training points, where it ends below them, the label right below, how far up it is carried). Of a `seeds` run of `lorenz_partial_observe`: `seeds.csv` (one row per seed: the events as in Fig. 1's, the verdicts of its two training-point models, the flags, the class and the route), `seeds.json` (the same with the label of every grid point), `train_point_models.csv` (every seed's two training-point models: the verdict and the quantities it is made of), `summary.json` (each event over the seeds; the seeds of each class; the seeds whose two training-point models both reproduce their training points; the share of class A over all seeds and over those).
