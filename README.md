# rcbif

Code and data behind the paper *"How far can reservoir computing predict routes to chaos?"* (working title).

A reservoir computer is trained on a few time series of a parametrised dynamical system, each at one parameter value (a training point), and run as a closed loop. The closed-loop models of the training points are combined -- two give a line, three a plane -- or one model's feedback is scaled by a gain, and the result is swept along its parameter. The bifurcations of the target appear along the sweep, although no parameter of the target was given to the model. Every number quoted in the paper is produced by the scripts here and stored under `outputs/<group>/<run>/metrics/`.

| figure | system | observed | what is swept | baseline |
| --- | --- | --- | --- | --- |
| Fig. 1 | Lorenz (sigma = 10, beta = 8/3) along rho | x, y, z | the models of the records at rho = 10 and 20 mixed along rho (the line); the rho = 20 model at feedback gain eps (the gain); both over 20 reservoir seeds | the same runs with a random input layer |
| Fig. 2 | Rossler (b = 0.2), the (a, c) plane | x, y, z | the three vertex models of the triangle (0.12, 2), (0.35, 2), (0.12, 7) mixed with barycentric weights (the plane) | the same with a random input layer (its readout has a ridge of 1e-14) |
| Fig. 3 | Lorenz along rho | x only | the models of the records at rho = 25 and 30 mixed along rho (the line); the same over 20 reservoir seeds; the target is Fig. 1's | the same runs with a random input layer and no preshaping |

## Reproducing the figures

```sh
pip install -e ".[plot]"
python scripts/run.py configs/lorenz_full_observe/line.json line --smoke    # a few grid points, into outputs/smoke/ (a few minutes)
```

`python scripts/run.py configs/<group>/<experiment>.json <run>` runs one run and rewrites its tables under `outputs/<group>/<run>/`; compare them with the committed ones (`git diff outputs/`). `--workers N` sets the number of processes (by default the machine's CPUs). The tables do not depend on it; BLAS runs single-threaded (set by `scripts/run.py`), which bit-for-bit reproduction needs. The figure scripts read only the committed tables (and `raw/`, the orbits, for the panels in (x, y, z), the animations and the Fig. 2 diagrams along lines) and write to `figures/<group>/`. The paper's figures: `python scripts/make_paper_figures.py` draws each with the paper's settings into `figures/paper/fig<N>.png` and `.pdf` (its table says which figure of the paper is which; `python scripts/make_paper_figures.py fig1 fig5` for some of them).

The time of a run is given in CPU hours: its wall-clock time times its processes. The runs were measured one at a time, each alone on one 16-core, 32-thread machine (32 processes: divide by 32 for the wall-clock time).

### Fig. 1: Lorenz, fully observed

The models' runs read the box they are held to from the target's run (Fig. 3's too): run the target first.

| run | command | CPU hours |
| --- | --- | --- |
| the target | `python scripts/run.py configs/lorenz_full_observe/line.json truth` | 8.3 |
| the line | `python scripts/run.py configs/lorenz_full_observe/line.json line` | 3.5 |
| the line, baseline | `python scripts/run.py configs/lorenz_full_observe/line.json line_random` | 2.1 |
| the gain | `python scripts/run.py configs/lorenz_full_observe/gain.json gain` | 0.7 |
| the gain, baseline | `python scripts/run.py configs/lorenz_full_observe/gain.json gain_random` | 0.3 |
| the gain's reference: the Lorenz system at rho = 20 plus kappa times the Euler field E(u) = u, kappa = ln(eps) / dt, read as the target is | `python scripts/run.py configs/lorenz_full_observe/gain.json gain_reference` | 3.8 |
| the line's two branches of the separatrix method, at rho = 13.8 and 13.9 | `python scripts/run.py configs/lorenz_full_observe/branches.json` | < 0.1 |
| 20 seeds | `python scripts/run.py configs/lorenz_full_observe/seeds.json seeds` | 65.3 |
| 20 seeds, baseline | `python scripts/run.py configs/lorenz_full_observe/seeds.json seeds_random` | 45.9 |

| figure | command |
| --- | --- |
| `fig1_line.png` (with the training data and the RC's attractors at rho = 24.4 and 28 in (x, y, z)), `fig1_gain.png` | `python scripts/plot_lorenz_route.py --orbits 24.4 28` |
| `fig1_line_random.png`, `fig1_gain_random.png` | `python scripts/plot_lorenz_route.py --line lorenz_full_observe/line_random --gain lorenz_full_observe/gain_random` |
| `fig1_gain_reference.png` (the gain's reference, drawn as the gain is) | `python scripts/plot_lorenz_route.py --line none --gain none --reference lorenz_full_observe/gain_reference --no-spectra` |
| `line.gif` (one frame per second grid point, 60 ms each; `--every 1` for every one) | `python scripts/gif_lorenz_route.py --run lorenz_full_observe/line` |
| `seed_routes.png` | `python scripts/plot_lorenz_seed_routes.py` |
| `separatrix.png` (the branches below and above the homoclinic explosion) | `python scripts/plot_lorenz_separatrix.py` |

### Fig. 2: Rossler, the (a, c) plane

The RC's runs read the box they are held to from the target's runs (the plane's target for the plane and the corner, the line's target for the line c = 5), a sections run reads the orbits of its plane run, and the curves read every plane and corner: run each after those it reads.

| run | command | CPU hours |
| --- | --- | --- |
| the target's plane | `python scripts/run.py configs/rossler_full_observe/plane.json plane_truth` | 22.3 |
| the RC's plane | `python scripts/run.py configs/rossler_full_observe/plane.json plane_mixture` | 21.4 |
| the RC's plane, baseline | `python scripts/run.py configs/rossler_full_observe/plane.json plane_mixture_random` | 19.3 |
| the sections of their chaotic points | `python scripts/run.py configs/rossler_full_observe/plane.json sections_plane_truth` (and `sections_plane_mixture`, `sections_plane_mixture_random`) | 1.7 (and 9.0, 7.3) |
| the target's corner at its Zero-Hopf point | `python scripts/run.py configs/rossler_full_observe/zero_hopf.json zh_truth` | 8.5 |
| the RC's corner | `python scripts/run.py configs/rossler_full_observe/zero_hopf.json zh_rc` | 11.7 |
| the RC's own fixed points on its corner | `python scripts/run.py configs/rossler_full_observe/zero_hopf.json zh_rc_fixed_points` | 0.5 |
| the bifurcation curves | `python scripts/run.py configs/rossler_full_observe/bifurcation_curves.json` | < 0.1 (one process) |
| the line c = 5 (a 0.02 ... 0.40, step 0.002): the target, the RC, its baseline | `python scripts/run.py configs/rossler_full_observe/c_line.json c_line_truth` (and `c_line_mixture`, `c_line_mixture_random`) | 1.3 (and 1.5, 1.3) |

| figure | command |
| --- | --- |
| `planes.png` | `python scripts/plot_rossler_plane.py` |
| `planes_random.png` | `python scripts/plot_rossler_plane.py --mixture rossler_full_observe/plane_mixture_random --sections-mixture rossler_full_observe/sections_plane_mixture_random --zh-truth none --zh-mixture none --name planes_random` |
| `return_maps.png` | `python scripts/plot_rossler_returnmaps.py` |
| `records.png` (the training data) | `python scripts/plot_rossler_records.py` |
| `c_lines.png`, `a_lines.png` (diagrams along lines of the plane) | `python scripts/plot_rossler_clines.py`, `python scripts/plot_rossler_clines.py --along a --at 3` |
| `c_line.png` (the line c = 5: the bifurcation diagrams of the target, the RC and its baseline) | `python scripts/plot_rossler_line.py` |
| `c_line.gif` (the line c = 5: the three orbits in (x, y, z), one frame per point) | `python scripts/gif_rossler_line.py` |

### Fig. 3: Lorenz, x observed

| run | command | CPU hours |
| --- | --- | --- |
| the line | `python scripts/run.py configs/lorenz_partial_observe/line.json line` | 5.3 |
| the line, baseline | `python scripts/run.py configs/lorenz_partial_observe/line.json line_random` | 5.4 |
| 20 seeds | `python scripts/run.py configs/lorenz_partial_observe/seeds.json seeds` | 124.9 |
| 20 seeds, baseline | `python scripts/run.py configs/lorenz_partial_observe/seeds.json seeds_random` | 126.5 |

| figure | command |
| --- | --- |
| `fig3_line.png` | `python scripts/plot_lorenz_route.py --line lorenz_partial_observe/line --gain none --out lorenz_partial_observe --prefix fig3` (the target is Fig. 1's) |
| `records.png` (the training data: the target in (x, y, z) and the x the loop is given) | `python scripts/plot_lorenz_partial_records.py` |
| `fig3_line_random.png` | the same with `--line lorenz_partial_observe/line_random` |
| `line.gif` | `python scripts/gif_lorenz_route.py --run lorenz_partial_observe/line` |
| `seed_routes.png` | `python scripts/plot_lorenz_seed_routes.py --experiments "lorenz_partial_observe/seeds lorenz_partial_observe/seeds_random"` |

## What is where

```text
configs/<group>/        one directory per figure: lorenz_full_observe (Fig. 1), rossler_full_observe (Fig. 2), lorenz_partial_observe (Fig. 3)
  data.json             the target and its sampling
  rc.json               the reservoir, the records it is trained on, the readout (rc_random.json: the baseline)
  classifier.json       the measurement of a point: rollout windows, section, thresholds
  <experiment>.json     one per experiment; its "runs" name what is run, with which rc file
scripts/
  run.py                runs one run from a config (data only)
  plot_*.py, gif_*.py   the figures, one script per figure, from the committed tables
  plotting/             what the figure scripts share: files.py (where the tables are, the readers), style.py (how a label
                        looks), lorenz.py (what the figures of Figs. 1 and 3 read off a run), rossler.py (the labels of Fig. 2)
  check_gates.py        recomputes the two lambda_1 constants the classifier's gates scale with
src/rcbif/
  systems.py            Lorenz and Rossler: vector fields, Jacobians, equilibria; the time-dt map (fixed-step DOP853)
  configuration_reservoir.py   the reservoir: A_0, slow-spectrum preshaping, the anchored or random input layer
  run_reservoir.py      driving the reservoir with a series; the least-squares readout; the reach and the starts of a model
  closed_loop.py        the trained reservoir on its own output: one readout at a gain (CloopEps), a mixture of readouts (CloopMix)
  reference_map.py      the target's time-dt map with the same interface as a closed loop
  analysis.py           Newton (fixed points; fold, Hopf and Zero-Hopf points), continuation, Lyapunov exponents, unit-circle crossings
  classify.py           the settings of classifier.json, the section at the maxima of a coordinate, the period, the orbit label
  multistart.py         measure_point: one point read from many starts (fixed points, orbits, attractors, their ranking)
  io.py                 the configuration of a run, its grid, its output directory and tables
  lorenz_route/         the Lorenz route as Figs. 1 and 3 read it --
    names.py              the names of the fixed points from their readouts: the origin, on the z axis, C+-, other
    point.py              one point of a sweep, with where the orbits that leave each unstable fixed point go
    separatrix.py         the two branches of the origin's unstable manifold (Sparrow's separatrix method)
    events.py             the events of a sweep: the origin's loss of stability, the homoclinic explosion, the Hopf points, chaos
    tables.py             the tables of a sweep and of a seed study
  lorenz_full_observe/, rossler_full_observe/, lorenz_partial_observe/   one package per figure, one module per role --
    setup.py              the conventions of a run, read from its configs
    train_point.py        the model of a training point (Fig. 3: whether it reproduces its training point)
    pred_point.py         one point of the sweep: the line, the gain, the triangle's mixture, or the target
    routes.py             Fig. 3: the class of a sweep's route
    return_map.py, curves.py, continuation.py   Fig. 2: the section and its first-return map; the target's curves; the RC's own
                          fixed points followed along c
    tables.py             the tables only that figure writes
    run.py                what scripts/run.py runs
outputs/<group>/<run>/metrics/   committed: the tables and config_snapshot.json (the configuration the run used)
outputs/<group>/<run>/raw/       not tracked: the orbits
outputs/<group>/<run>/s<kk>/     not tracked: each seed of a seed study, laid out as a run
figures/<group>/                 not tracked: the figures
figures/paper/                   not tracked: the paper's figures (scripts/make_paper_figures.py)
```

The committed tables were made with Python 3.13.7, NumPy 2.4.1 and SciPy 1.17.0 (OpenBLAS 0.3.30), one BLAS thread per process.

## The tables

A list in a cell is joined by `|`. The grid point of a sweep is `x` (rho along a line, eps along the gain).

### Figs. 1 and 3: a sweep (`lorenz_full`, `lorenz_partial` runs)

`points.csv`, one row per grid point:

* `label`: the rank-1 attractor's label -- `fixed point`, `period-k`, `torus`, `chaotic`, `unresolved`; `diverged` when every orbit left the target. Attractors are ranked by whether the training starts reach them, then by complexity.
* `fixed_point_class`: for a fixed point, its name (below).
* `period`, `lambda1`, `lambda2`, `lambda3`: its period and Lyapunov exponents (per time unit).
* `rank2_label`, `labels` (the labels of all its attractors, in rank order), `n_attractors`.
* `n_starts`, `n_diverged`: the orbits started (from states of the training records, evenly spread -- eight in all (`n_starts`), or for Fig. 2's RC four from each vertex's records (`starts_per_vertex`) --; for a model of the target, also from the states its reservoir reaches by listening to each of the target's stable equilibria at the same parameter value, a constant input for the warm-up length -- an attractor reached only from these ranks below those the training starts reach --; and on both sides of every unsaturated fixed point along its unstable directions), and how many of them left the target (diverged). A model of the target has left it when a sample of its orbit lies outside the box of its run (`src/rcbif/target_box.py`), or when its reservoir is pinned at the rails of tanh. The box is the target's own extent over the parameter values the run explores: the target's run (`box_from` in the experiment's config) writes, at every point, the smallest and largest value of each observed coordinate over the orbits of all its attractors, after their transient (`x_min`, `x_max`, ... in its points.csv or plane.csv); the box takes the smallest and the largest of these over the points within the run's grid (for Fig. 3, the x of Fig. 1's target over rho = 0 ... 45; for the corners of the Zero-Hopf points, the plane's target over the RC's corner), each side then widened at both ends by `box_margin` (0.1) of its length. The gain, whose variable the target does not have, takes the line's box (Fig. 1's target over rho = 0 ... 60, `box_rho`). The target itself has left when it lies farther than `runaway` (10) reaches from its data. A model's runs read the target's table: run the target first.
* `reach`: the scale the thresholds are fractions of; `state_scale`: the largest per-coordinate extent of the starts in the model's state space (the scale of the pitchfork's neighbourhood). `seconds`.

`fixed_points.csv`, one row per fixed point and grid point:

* `class`: the name, from its readout -- `origin` (the one fixed point nearest 0, within 2 % of the reach), `mirror pair` (C+-: along rho, the fixed point every coordinate of which lies within 50 % of that of the target's own C+- on its side of x = 0 -- of 0.5 where that coordinate is below 1 --, the nearest to it when there are several, with no symmetry asked of the pair; along the gain, which has no target to compare with, a fixed point whose mirror image -- (-x, -y, z), or -x of x alone -- is another fixed point within 5 % of its size), `z-axis` (its own mirror image), `other`.
* `stable`, `saturation` (the fraction of reservoir units at the rails), `readout`.
* `mod1`, `mod2`, `mod3`: the moduli of the three leading multipliers; `pair_mod`: of the leading complex pair; `mu1_re`, `mu1_im`: the leading multiplier.
* `leads_to`: for an unstable fixed point, the labels of the attractors reached by the orbits started along its unstable directions (empty when none reached one); `cycle_around`: whether one of them is a periodic orbit around it.

`maxima.csv`: the maxima of z (Fig. 3: of |x|) along the rank-1 attractor at every grid point (`values`); `source` names the attractor (`rank1`). Fig. 1's target also has `maxima_x.csv`, the same with the maxima of |x|: Fig. 3 lays this target under its line.

`root_locus.csv`: the eigenvalues of the closed loop that training moves, at every grid point (`re`, `im`). For the baseline, which moves every eigenvalue: those outside the disc of A_0.

`spectrum.csv` (the RC's runs): the reservoir's eigenvalues, `moved_by_training` where the closed loop moves them; for the baseline, the closed loop's eigenvalues at each training point's model, flagged outside the disc of A_0.

`separatrix.csv`, one row per branch of the origin's unstable manifold and grid point, where the origin is unstable and C+- stable (`applies`): the two orbits that leave the origin at `delta` along its leading unstable direction, followed for `horizon` time units -- `diverged`, `sides` (the side of each maximum of the section's coordinate, R or L), `switches` (changes of side), `late_switches` (those in the last window, the tail a sweep reads), `lambda1`, `chaotic` (not at rest, changing side in that window, and lambda1 above the chaos gate). A branch that leaves the target has `diverged` and is read no further.

`records.csv` (Fig. 1, the RC's runs): the records the models are trained on (`rho`, `start`, `step`, `warm` -- a warm-up row --, `x`, `y`, `z`). Fig. 3's line: the target's records at the two training points, on its attractor, in its three coordinates (`rho`, `step`, `warm`, `x`, `y`, `z`; the loop is given x alone).

The line's branches (`lorenz_full_branches`, Fig. 1): `points.csv`, `fixed_points.csv`, `maxima.csv`, `root_locus.csv` and `separatrix.csv` at the two rho -- the line's rows there -- and, not tracked, `raw/branches.npz`: each branch in (x, y, z) up to where it diverges.

`train_point_models.csv` and `.json` (Fig. 3, the RC's runs): the two training-point models -- `success`, whether it reproduces its training point, and what that verdict is made of: the label, size (`loop_absx_max`) and exponents (`loop_le1..3`) of its closed loop at the sweep's grid point there, against the target's (`truth_*`), and the valid prediction times (`vpt_*`, in Lyapunov times); the fit, `W_out_norm`, `M = W_out Q` (`M1..`, `M_norm`), the readout's least-squares solve (`readout_*`).

`events.json`, the events along the sweep, scanning upward:

* `origin_stable`: the runs of grid points where the origin is stable; `origin_unstable`: the first grid point at which it is not.
* `origin_losses`: every loss of the origin's stability -- `between` (the grid points), `x` (interpolated), and at the upper grid point `multiplier` (real positive, real negative, complex), `continued` (whether the origin there is the fixed point nearest, in the model's state space, to the origin of the lower grid point), `near` (the unsaturated fixed points nearer to the origin, in state space, than `pitchfork_radius` (1) times `state_scale`: name, stability, side along the origin's leading eigenvector, distance) and `kind` -- `pitchfork` (a real multiplier through +1, the origin continued, a stable fixed point near it on each side; no mirror symmetry is asked), `real, one-sided` (stable fixed points near it on one side only), `real, no stable fixed point near`, `real, origin not continued` (another fixed point took the origin's name, a fold say), `flip`, `Hopf`. `pitchfork`, `pitchfork_between`: the first pitchfork.
* `mirror_pair_from`: the first grid point with a C+-.
* `hopf_C+`, `hopf_C-` (`hopf`, both): where the complex pair of C+ / C- crosses the unit circle (interpolated linearly between the two neighbouring grid points where its modulus passes 1; the figures write those two grid points instead); `hopf_C+_kind`, `hopf_C-_kind`: `supercritical` when the orbits that leave the fixed point on its unstable side settle on a periodic orbit around it, `subcritical` otherwise, `undetermined` when they never settle -- read at the first grid point at which they have settled (`hopf_C+_kind_x`, `hopf_C-_kind_x`).
* `chaos_from`: the first grid point whose rank-1 label is chaotic; `leaves_from`: the first one above it whose every orbit left the target.
* `homoclinic_+`, `homoclinic_-` (`homoclinic`, either): between which grid points the origin's unstable branch towards larger / smaller x starts to go over to the other side (none below, at least one change of side above), read where `separatrix.csv` applies and the branch has not diverged; `branch_chaos_+`, `branch_chaos_-`: the first grid point at which that branch is chaotic instead of coming to rest on C+-.
* `labels`, `fixed_point_class`: the rank-1 label and the fixed point's name at every grid point.
* Fig. 1's baseline: `moved_count`, the fewest and the most eigenvalues outside the disc of A_0. Fig. 3's line: `route` (the rank-1 labels along decreasing rho), `route_class` and `route_description` -- `A` the chaos holds between the training points, ends within 1.5 of the target's end of chaos (r_A = 24.06) and is followed by C+- right below it; `C` it ends there but is followed by something else; `C1` it does not end within 1.5 of it; `E` it is lost between the training points --, `route_flags` (what the class is made of: `chaos_down`, `end_of_chaos`, `chaos_free_below`, `below`, `below_fixed_point`, `band`, `upper_limit`).

### Figs. 1 and 3: a seed study (`seeds`, `seeds_random`)

Each seed is laid out as a run in `outputs/<group>/<run>/s<kk>/<method>/` (not committed).

* `seeds.csv`, one row per seed and method: the fit (`fit_max`) and the readouts' ranks, and the events of `events.json` -- of the homoclinic explosion the lowest interval of each branch; the Hopf point of C+ and of C- the study follows (Fig. 1: the first above the training points, `hopf_C+_above`; Fig. 3: the one nearest the target's 24.74, `hopf_C+_nearest`); the number of grid points of each label. Fig. 3 adds whether each training-point model reproduces its training point (`train_point_A_ok`, `train_point_B_ok`), the route's flags, `route_class` and `route`.
* `seeds.json`: the same, with the label at every grid point and the readouts' solves.
* `summary.json`, per method: each event over the seeds (how many seeds have it, median, range, by seed); how many seeds never have a stable origin; how the origin first loses stability; the kind of the Hopf point the study follows. Fig. 3 adds the seeds of each class, those whose two training-point models both reproduce their training points, and the share of class A over all seeds (`rate_all`) and over those (`rate_given_train_point_pass`).
* `train_point_models.csv` (Fig. 3): the two training-point models of every seed.

### Fig. 2: the plane

`plane.csv` (`rossler_plane` runs), one row per point (a, c):

* `label`, `period`, `lambda1..3`, `rank2_label`, `n_attractors`, `n_starts`, `n_diverged`, `n_extensions` (how many times the rollout window was extended before the orbit could be read), as in `points.csv`.
* The census of the two equilibria, P2 (inner) and P1 (outer): `P2_found`, `P2_stable`, `P2_pair_mod` and `P2_pair_arg` (the modulus and argument of its leading complex pair), `P2_real` (its leading real multiplier), `P2_x`, `P2_y`, `P2_z`; the same for P1.
* The mixture: the barycentric weights `w0`, `w1`, `w2`, `sum_abs_w`, `inside` (whether the point lies in the triangle), `moving_eigs` (the eigenvalues training moves). The target: `record` (`leaves` where the target's own orbit from its start diverges: the point is labelled `fixed point` if one of its equilibria is stable -- the record starts outside its basin --, `diverged` otherwise).
* `index`: the point's entry in `raw/attractors.npz` (and, for the line c = 5, in `raw/tails.npz`: the rank-1 attractor's orbit in (x, y, z)). `seconds`.

`spectrum.csv` (the mixture): as in Figs. 1 and 3. `records.csv` (the mixture): the record of the target at each vertex of the triangle (`a`, `c`, `step`, `warm`, `x`, `y`, `z`).

`sections.csv` (`rossler_sections` runs), one row per chaotic point of a plane run: the first-return map of the section -y at the local minima of y -- `n_points`, `count` (its extrema), `gap`, `thickness`, `kind` (`spiral` 1 extremum, `screw` 2, `funnel` 3 or more; `banded` when gappy, `scattered` when too thick to be a curve; `diverged`, `no section`).

`curves.json` (`rossler_curves`): the target's Hopf curves of P2 and P1 (`hopf_P2`, `hopf_P1`), its fold and its Zero-Hopf point (analytic); for every plane and corner run, the Hopf crossings of P2 and P1 in its census.

`zh_rc_fixed_points` (`rossler_fixed_points`), the mixture's own fixed points on its corner, every column a followed along c by continuation:

* `fixed_points.csv`, one row per point of a branch: `side` (the equilibrium it stands for, P2 or P1 past the fold), `a`, `c`, `x`, `y`, `z`, `pair_mod`, `pair_arg`, `real`, `rails` (the fraction of units at the rails), `stable`, `heading` (the branch's direction in c).
* `bifurcations.csv`, one row per fold or Hopf point, solved by Newton on its augmented system: `kind`, `side`, the point (`a`, `c`, `x`, `y`, `z`), its multipliers (`pair_mod`, `pair_arg`, `real`), `rails`, `c_start` (where Newton started), `converged`, `residual`.
* `events.json`: per column the Hopf points, the fold, the complex pair's modulus there and why the branch ended (`columns`); the Zero-Hopf point (`zero_hopf`), solved by Newton on the fold's and the Hopf point's conditions together.
