# rcbif

The implementation of the paper [1]: reservoir computing that reproduces the bifurcations of a dynamical system, at parameter values it was not trained on, from time series at a few parameter values.

A reservoir computer is trained on a few time series of a parametrised dynamical system, each at one parameter value (a training point), and run as a closed loop. The closed-loop models of the training points are combined -- two give a line, three a plane -- or one model's feedback is scaled by a gain, and the result is swept along its parameter. The bifurcations of the target appear along the sweep, although no parameter of the target was given to the model. The reservoir is designed as in [2]: its input layer is built from an invariant subspace of the reservoir matrix (the anchored input layer), so that training moves only a few eigenvalues of the closed loop and the others stay fast. When only x is observed, the reservoir matrix is also given a few slow eigenvalues before training (slow-spectrum preshaping [3]). The baselines take a random input layer instead. The scripts here take every run, store its tables under `outputs/<group>/<run>/metrics/`, and draw its figures and animations from them.

## Figures

The figures and animations are in the repository (`figures/`, PNG and GIF), drawn in the Docker image from the committed tables by the commands below. Four of the animations, each sweeping one run with one frame per point:

![The Lorenz line, fully observed](figures/lorenz_full_observe/line.gif)

Lorenz, fully observed, the line (the models at rho = 10 and 20 mixed along rho). Each frame shows the RC's orbits in (x, y, z), the first-return map of the maxima, the eigenvalues of the closed loop, and the bifurcation diagram and the Lyapunov exponents of the whole sweep, with a cursor at the frame's point.

![The Lorenz gain, fully observed](figures/lorenz_full_observe/gain.gif)

Lorenz, fully observed, the gain (the model at rho = 20, its feedback scaled by eps), shown as the line is.

![The Rossler line c = 5](figures/rossler_full_observe/c_line.gif)

Rossler, the line c = 5 of the (a, c) plane. Each frame shows the orbits of the target, the RC and its baseline side by side.

![The Lorenz line, x observed](figures/lorenz_partial_observe/line.gif)

Lorenz, only x observed, the line (the models at rho = 25 and 30 mixed along rho), its orbits in delay coordinates.

The paper's figures, as `python scripts/make_paper_figures.py` lays them out (`figures/paper/`):

| the paper's figure | what it shows |
| --- | --- |
| [Fig. 1](figures/paper/fig1.png) | Lorenz, fully observed, the line, with the training data and the RC's attractors at rho = 24.4 and 28 |
| [Fig. 2](figures/paper/fig2.png) | Lorenz, fully observed, the gain |
| [Fig. 3](figures/paper/fig3.png) | Rossler, the (a, c) planes of the target, the RC and its baseline, with first-return maps |
| [Fig. 4](figures/paper/fig4.png) | Lorenz, only x observed, the line |
| [Fig. 5](figures/paper/fig5.png) | the separatrix method: the two branches of the origin's unstable manifold below and above the homoclinic explosion |
| [Fig. 6](figures/paper/fig6.png) | Lorenz, fully observed, the line's baseline (random input layer) |
| [Fig. 7](figures/paper/fig7.png) | the gain's reference: the Lorenz system at rho = 20 plus kappa times the Euler field |
| [Fig. 8](figures/paper/fig8.png) | Lorenz, fully observed, the line and the gain over 20 reservoir seeds, with their baselines |
| [Fig. 9](figures/paper/fig9.png) | Rossler, the training data |
| [Fig. 10](figures/paper/fig10.png) | Lorenz, only x observed, the training data |
| [Fig. 11](figures/paper/fig11.png) | Lorenz, only x observed, the line over 20 reservoir seeds, with its baseline |

## What is computed

Three groups of runs, each with its own directory under `configs/`, `outputs/` and `src/rcbif/`:

| group | system | observed | what is swept | baseline |
| --- | --- | --- | --- | --- |
| `lorenz_full_observe` | Lorenz (sigma = 10, beta = 8/3) along rho | x, y, z | the models of the records at rho = 10 and 20 mixed along rho (the line); the rho = 20 model at feedback gain eps (the gain); both over 20 reservoir seeds | the same runs with a random input layer |
| `rossler_full_observe` | Rossler (b = 0.2), the (a, c) plane | x, y, z | the training-point models at the three vertices of the triangle (0.12, 2), (0.35, 2), (0.12, 7) mixed with barycentric weights (the plane) | the same with a random input layer (its readout has a ridge of 1e-14) |
| `lorenz_partial_observe` | Lorenz along rho | x only | the models of the records at rho = 25 and 30 mixed along rho (the line); the same over 20 reservoir seeds; the target is that of `lorenz_full_observe` | the same runs with a random input layer and no preshaping |

The docstrings and the configs call the three groups Fig. 1, Fig. 2 and Fig. 3, in this order (not the paper's numbers, which are those of Figures above).

## Where the code is

```text
Dockerfile              the environment the runs are made in (Running, below)
requirements.lock       the versions of the libraries it installs
configs/<group>/        the configuration of a group
  data.json             the target and its sampling
  rc.json               the reservoir, the records it is trained on, the readout (rc_random.json: the baseline)
  classifier.json       the measurement of a point: rollout windows, section, thresholds
  <experiment>.json     one per experiment; its "runs" name what is run, with which rc file
src/rcbif/              the package that takes the data
  systems.py            Lorenz and Rossler: vector fields, Jacobians, equilibria; the time-dt map (fixed-step DOP853)
  configuration_reservoir.py   the reservoir: A_0, slow-spectrum preshaping [3], the anchored [2] or random input layer
  run_reservoir.py      driving the reservoir with a series; the least-squares readout
  closed_loop.py        the trained reservoir on its own output: one readout at a gain (CloopEps), a mixture of readouts
                        (CloopMix; the predictor functions of [5] combined)
  reference_map.py      the target's time-dt map with the same interface as a closed loop
  analysis.py           Newton (fixed points; fold, Hopf and Zero-Hopf points), continuation, Lyapunov exponents, unit-circle crossings
  classify.py           the settings of classifier.json, the reach, the section at the maxima of a coordinate, the period, the orbit label
  multistart.py         measure_point: one point read from many starts (fixed points, orbits, attractors, their ranking)
  target_box.py         where an orbit has left the target: the box a model is held to (from the target's run), the target's own bounds
  io.py                 the configuration of a run, its grid, its output directory and tables
  lorenz_route/         the Lorenz route, read the same way in both Lorenz groups --
    names.py              the names of the fixed points from their readouts: the origin, on the z axis, C+-, other
    point.py              one point of a sweep, with where the orbits that leave each unstable fixed point go
    separatrix.py         the two branches of the origin's unstable manifold (the separatrix method of [4])
    train_point.py        the training-point model as both groups hand it to a sweep
    pred_point.py         where Newton starts from; the line (two training-point models mixed along rho), in both groups
    events.py             the events of a sweep: the origin's loss of stability, the homoclinic explosion, the Hopf points, chaos
    tables.py             the tables of a sweep and of a seed study
    run.py                what the runs of both groups share: the box a model is held to, a seed's configuration, the printout
  lorenz_full_observe/, rossler_full_observe/, lorenz_partial_observe/   one package per group, one module per role --
    setup.py              the conventions of a run, read from its configs
    train_point.py        the model of a training point (x observed: whether it reproduces its training point)
    pred_point.py         one point of the sweep: the gain or the target (Lorenz, fully observed), the triangle's mixture or
                          the target (Rossler); the Lorenz line is lorenz_route's
    routes.py             x observed: the class of a sweep's route
    return_map.py, curves.py, continuation.py   Rossler: the section (after that of [6]) and its first-return map; the target's curves; the RC's
                          own fixed points followed along c
    tables.py             the tables only that group writes
    run.py                what scripts/run.py runs
scripts/
  run.py                runs one run from a config (data only)
  plot_*.py, gif_*.py   the figures and animations, one script each, from the committed tables
  plotting/             what they share: files.py (where the tables are, the readers, saving), style.py (how a label looks),
                        paper.py (the width and type sizes they are drawn at), placement.py (where a legend goes), space.py
                        (the panels in (x, y, z)), lorenz.py (what the Lorenz figures read off a run), rossler.py (the labels of
                        the Rossler plane), return_maps.py (the first-return maps, from a sections run)
  make_gifs.py          every animation (below)
  make_paper_figures.py the figures as the paper lays them out (below)
  check_gates.py        recomputes the two lambda_1 constants the classifier's gates scale with
outputs/<group>/<run>/metrics/   in the repository: the tables and config_snapshot.json (the configuration the run used)
outputs/<group>/<run>/raw/       made by the run, not in the repository: the orbits
outputs/<group>/<run>/s<kk>/     made by the run, not in the repository: each seed of a seed study, laid out as a run
figures/<group>/                 made by the figure scripts, in the repository (PNG and GIF; the PDFs are not): the figures and animations
figures/paper/                   made by make_paper_figures.py, in the repository (PNG): the paper's layout of them
```

## Running

The runs are made in the Docker image of `Dockerfile`: Python 3.13.7 and the libraries of `requirements.lock`, BLAS on one thread per process, and OpenBLAS held to its Haswell kernels (the instructions of almost every x86-64 machine), whatever the machine's processor. The result of a run depends on the last digits of the arithmetic -- near the onset of chaos a long transient can end or not --, and these change with the library versions, the operating system and the kernels OpenBLAS picks for the processor; the image holds them fixed. NumPy, however, still picks its own instructions for the processor: the committed tables were made on a processor with AVX-512, and on one without it a few functions (`exp`, `log`) and the order of equal values in a sort can differ in the last digit -- in this code the last digits of the Lyapunov exponents, the gain's reference (kappa = ln(eps) / dt) and the order of the starts along the unstable directions of a fixed point --, so that a few labels may differ there. The reservoir itself (`tanh` and the matrix products) is not affected.

```sh
docker build -t rcbif .
docker run --rm -v "$PWD":/work rcbif python scripts/run.py configs/lorenz_full_observe/line.json line --smoke    # a few grid points, into outputs/smoke/ (a few minutes)
docker run --rm -v "$PWD":/work rcbif python scripts/run.py configs/lorenz_full_observe/line.json line             # one run
docker run --rm -v "$PWD":/work rcbif python scripts/plot_lorenz_route.py --orbits 24.4 28                        # its figures
```

Without Docker, `pip install -e ".[plot]" -c requirements.lock` installs the same versions; the tables then agree with the committed ones up to the last digits, and a few labels near the onset of chaos or among the periodic windows may differ.

Below, `python ...` stands for `docker run --rm -v "$PWD":/work rcbif python ...`. `python scripts/run.py configs/<group>/<experiment>.json <run>` runs one run and rewrites its tables under `outputs/<group>/<run>/`; compare them with the committed ones (`git diff outputs/`) -- all but the time each point took (the `seconds` columns and entries) and `workers` in `config_snapshot.json`. `--workers N` sets the number of processes (by default the machine's CPUs); the tables do not depend on it. The figure scripts read the committed tables and, for the orbits they draw -- the panels in (x, y, z), the first-return maps, the animations, the Rossler diagrams along lines --, the run's `raw/`, which the run writes and the repository does not hold: such a figure needs its run first. They write to `figures/<group>/`, over the committed figures, which were drawn this way.

The time of a run is given in CPU hours: its wall-clock time times its processes. The runs were measured one at a time, each alone on one 16-core, 32-thread machine (32 processes: divide by 32 for the wall-clock time).

### `lorenz_full_observe`: Lorenz, fully observed

The models' runs read the box they are held to from the target's run (those of `lorenz_partial_observe` too): run the target first.

| run | command | CPU hours |
| --- | --- | --- |
| the target | `python scripts/run.py configs/lorenz_full_observe/line.json truth` | 8.5 |
| the line | `python scripts/run.py configs/lorenz_full_observe/line.json line` | 3.6 |
| the line, baseline | `python scripts/run.py configs/lorenz_full_observe/line.json line_random` | 2.2 |
| the gain | `python scripts/run.py configs/lorenz_full_observe/gain.json gain` | 0.7 |
| the gain, baseline | `python scripts/run.py configs/lorenz_full_observe/gain.json gain_random` | 0.3 |
| the gain's reference: the Lorenz system at rho = 20 plus kappa times the Euler field E(u) = u, kappa = ln(eps) / dt, read as the target is | `python scripts/run.py configs/lorenz_full_observe/gain.json gain_reference` | 3.8 |
| the line's two branches of the separatrix method, at rho = 13.8 and 13.9 | `python scripts/run.py configs/lorenz_full_observe/branches.json` | < 0.1 |
| 20 seeds | `python scripts/run.py configs/lorenz_full_observe/seeds.json seeds` | 64.5 |
| 20 seeds, baseline | `python scripts/run.py configs/lorenz_full_observe/seeds.json seeds_random` | 44.7 |

| figure | command |
| --- | --- |
| `fig1_line.png` (with the training data and the RC's attractors at rho = 24.4 and 28 in (x, y, z)), `fig1_gain.png` | `python scripts/plot_lorenz_route.py --orbits 24.4 28` |
| `fig1_line_random.png`, `fig1_gain_random.png` | `python scripts/plot_lorenz_route.py --line lorenz_full_observe/line_random --gain lorenz_full_observe/gain_random` |
| `fig1_gain_reference.png` (the gain's reference, drawn as the gain is) | `python scripts/plot_lorenz_route.py --line none --gain none --reference lorenz_full_observe/gain_reference --no-spectra` |
| `line.gif`, `line_random.gif` (one frame at every other grid point, 60 ms each; `--every 1` for every one) | `python scripts/gif_lorenz_route.py --run lorenz_full_observe/line` (and `--run lorenz_full_observe/line_random`) |
| `gain.gif`, `gain_random.gif` (eps above 1 as wide as the stretch below it, as in `fig1_gain.png`; the frames evenly spaced along that axis) | `python scripts/gif_lorenz_route.py --run lorenz_full_observe/gain` (and `--run lorenz_full_observe/gain_random`) |
| `seed_routes.png` | `python scripts/plot_lorenz_seed_routes.py` |
| `separatrix.png` (the branches below and above the homoclinic explosion) | `python scripts/plot_lorenz_separatrix.py` |

### `rossler_full_observe`: Rossler, the (a, c) plane

The RC's runs read the box they are held to from the target's runs (the plane's target for the plane and the corner, the line's target for the line c = 5), a sections run reads the orbits of its plane run, and the curves read every plane and corner: run each after those it reads.

| run | command | CPU hours |
| --- | --- | --- |
| the target's plane | `python scripts/run.py configs/rossler_full_observe/plane.json plane_truth` | 22.2 |
| the RC's plane | `python scripts/run.py configs/rossler_full_observe/plane.json plane_mixture` | 21.5 |
| the RC's plane, baseline | `python scripts/run.py configs/rossler_full_observe/plane.json plane_mixture_random` | 19.9 |
| the sections of their chaotic points | `python scripts/run.py configs/rossler_full_observe/plane.json sections_plane_truth` (and `sections_plane_mixture`, `sections_plane_mixture_random`) | 1.7 (and 9.0, 7.3) |
| the target's corner at its Zero-Hopf point | `python scripts/run.py configs/rossler_full_observe/zero_hopf.json zh_truth` | 8.8 |
| the RC's corner | `python scripts/run.py configs/rossler_full_observe/zero_hopf.json zh_rc` | 11.9 |
| the RC's own fixed points on its corner | `python scripts/run.py configs/rossler_full_observe/zero_hopf.json zh_rc_fixed_points` | 0.5 |
| the bifurcation curves | `python scripts/run.py configs/rossler_full_observe/bifurcation_curves.json` | < 0.1 (one process) |
| the line c = 5 (a 0.02 ... 0.40, step 0.002): the target, the RC, its baseline | `python scripts/run.py configs/rossler_full_observe/c_line.json c_line_truth` (and `c_line_mixture`, `c_line_mixture_random`) | 1.3 (and 1.6, 1.4) |

| figure | command |
| --- | --- |
| `planes.png` | `python scripts/plot_rossler_plane.py` |
| `planes_random.png` | `python scripts/plot_rossler_plane.py --mixture rossler_full_observe/plane_mixture_random --sections-mixture rossler_full_observe/sections_plane_mixture_random --zh-truth none --zh-mixture none --name planes_random` |
| `return_maps.png` | `python scripts/plot_rossler_returnmaps.py` |
| `records.png` (the training data) | `python scripts/plot_rossler_records.py` |
| `c_lines.png`, `a_lines.png` (diagrams along lines of the plane) | `python scripts/plot_rossler_clines.py`, `python scripts/plot_rossler_clines.py --along a --at 3` |
| `c_line.png` (the line c = 5: the bifurcation diagrams of the target, the RC and its baseline) | `python scripts/plot_rossler_line.py` |
| `c_line.gif` (the line c = 5: the three orbits in (x, y, z), one frame per point) | `python scripts/gif_rossler_line.py` |

### `lorenz_partial_observe`: Lorenz, x observed

| run | command | CPU hours |
| --- | --- | --- |
| the line | `python scripts/run.py configs/lorenz_partial_observe/line.json line` | 5.3 |
| the line, baseline | `python scripts/run.py configs/lorenz_partial_observe/line.json line_random` | 5.9 |
| 20 seeds | `python scripts/run.py configs/lorenz_partial_observe/seeds.json seeds` | 125.9 |
| 20 seeds, baseline | `python scripts/run.py configs/lorenz_partial_observe/seeds.json seeds_random` | 134.1 |

| figure | command |
| --- | --- |
| `fig3_line.png` | `python scripts/plot_lorenz_route.py --line lorenz_partial_observe/line --gain none --out lorenz_partial_observe --prefix fig3` (the target is that of `lorenz_full_observe`) |
| `records.png` (the training data: the target in (x, y, z) and the x the loop is given) | `python scripts/plot_lorenz_partial_records.py` |
| `fig3_line_random.png` | the same with `--line lorenz_partial_observe/line_random` |
| `line.gif`, `line_random.gif` (the orbits in delay coordinates) | `python scripts/gif_lorenz_route.py --run lorenz_partial_observe/line` (and `--run lorenz_partial_observe/line_random`) |
| `seed_routes.png` | `python scripts/plot_lorenz_seed_routes.py --experiments "lorenz_partial_observe/seeds lorenz_partial_observe/seeds_random"` |

### The animations

`python scripts/make_gifs.py` draws every animation above into `figures/<group>/` (`python scripts/make_gifs.py lorenz_full_observe/gain` for one of them; its table names the script and the arguments of each). An animation sweeps one run: one frame per grid point (along the Lorenz lines every other one; along the gain, the frames evenly spaced on its axis, which gives eps above 1 as much width as the longer stretch below it). The Lorenz ones show, in each frame, the orbits in (x, y, z), the first-return map of the maxima, the eigenvalues of the closed loop, and the bifurcation diagram and the Lyapunov exponents of the whole sweep with a cursor at the frame's point; the Rossler one shows the orbits of the target, the RC and its baseline side by side. Each needs the `raw/` of its runs (for the line, also the target's).

### The paper's layout

`python scripts/make_paper_figures.py` lays the figures above out as the paper prints them, into `figures/paper/` (`python scripts/make_paper_figures.py fig2 fig4` for some of them; its table names the script and the arguments of each). It needs the `raw/` of `lorenz_full_observe/line` and `branches` and of the sections runs `sections_plane_truth` and `sections_plane_mixture` (after their planes), and stops at the first figure that cannot be drawn.

## The tables

A list in a cell is joined by `|`. The grid point of a sweep is `x` (rho along a line, eps along the gain).

### The Lorenz groups: a sweep (`lorenz_full`, `lorenz_partial` runs)

`points.csv`, one row per grid point:

* `label`: the rank-1 attractor's label -- `fixed point`, `period-k`, `torus`, `chaotic`, `unresolved`; `diverged` when no attractor is left and some orbit left the target. Every chaotic attractor is tested for a long transient: up to eight of its orbits are followed for `transient_check_tu` (4000) more time units, and if one of them leaves the target, comes to rest or settles on a periodic orbit, the chaos was a transient and is dropped, its orbits with it, those still chaotic too. Where its orbits land is counted as an attractor: one already found when the orbit lies on it (the same fixed point, or for a periodic orbit the test that groups orbits, `same_orbit`), which then counts as reached from the starts the chaos was reached from; a new one otherwise. A point whose only attractor was such a chaos is therefore `diverged` although some of its orbits had not left by the end of the test (the gain at eps = 1.038 and 1.039: 7 and 10 of the 20 orbits left). Attractors are ranked by whether the training starts reach them, then by complexity.
* `fixed_point_class`: for a fixed point, its name (below).
* `period`, `lambda1`, `lambda2`, `lambda3`: its period and Lyapunov exponents (per time unit).
* `rank2_label`, `labels` (the labels of all its attractors, in rank order), `n_attractors`.
* `n_starts`, `n_diverged`: how many orbits were started in all (from states of the training records, evenly spread -- eight, or for the Rossler RC four from each vertex's records (`starts_per_vertex`) --; for a model of the target, also from the states its reservoir reaches by listening to each of the target's stable equilibria at the same parameter value, a constant input for the warm-up length -- an attractor reached only from these ranks below those the training starts reach --; and on both sides of every unsaturated fixed point along its unstable directions), and how many of them left the target (diverged), the long-transient test's included. A model of the target has left it when its reservoir is pinned at the rails of tanh, or when its orbit lies outside the box of its run (`src/rcbif/target_box.py`) where it is looked at: in a rollout window, a sample of the part read (after the window's own transient, `rollout_transient`); in a Lyapunov run, its end; in the long-transient test and on a branch of the separatrix method, any sample. The box is the target's own extent over the parameter values the run explores: the target's run (`box_from` in the experiment's config) writes, at every point, the smallest and largest value of each observed coordinate over the orbits of all its attractors, after their transient (`x_min`, `x_max`, ... in its points.csv or plane.csv); the box takes the smallest and the largest of these over the points within the run's grid (with x observed, the x of the fully observed target over rho = 0 ... 45; for the corners of the Zero-Hopf points, the plane's target over the RC's corner), each side then widened at both ends by `box_margin` (0.1) of its length. The gain, whose variable the target does not have, takes the line's box (the target over rho = 0 ... 60, `box_rho`). The target itself has left when it lies farther than `runaway` (10) reaches from its data. A model's runs read the target's table: run the target first.
* `reach`: the scale the thresholds are fractions of; `state_scale`: the largest per-coordinate extent of the starts in the model's state space (the scale of the pitchfork's neighbourhood). `seconds`.

`fixed_points.csv`, one row per fixed point and grid point:

* `class`: the name, from its readout -- `origin` (the one fixed point nearest 0, within 2 % of the reach), `mirror pair` (C+-: along rho, the fixed point every coordinate of which lies within 50 % of that of the target's own C+- on its side of x = 0 -- of 0.5 where that coordinate is below 1 --, the nearest to it when there are several, with no symmetry asked of the pair; for the gain's reference (the Lorenz system plus kappa E), the same against its own C+-; along the gain, which has no target to compare with, a fixed point whose mirror image -- (-x, -y, z), or -x of x alone -- is another fixed point within 5 % of its size), `z-axis` (its own mirror image), `other`. The figures draw `z-axis` as `other`.
* `stable`, `saturation` (the fraction of reservoir units at the rails), `readout`.
* `mod1`, `mod2`, `mod3`: the moduli of the three leading multipliers; `pair_mod`: of the leading complex pair; `mu1_re`, `mu1_im`: the leading multiplier.
* `leads_to`: for an unstable fixed point, the labels of the attractors reached by the orbits started along its unstable directions (empty when none reached one); `cycle_around`: whether one of them is a periodic orbit around it.

`maxima.csv`: the maxima of z (x observed: of |x|) along the rank-1 attractor at every grid point (`values`); `source` names the attractor (`rank1`). The fully observed target also has `maxima_x.csv`, the same with the maxima of |x|: the line with x observed is drawn over it.

`root_locus.csv`: the eigenvalues of the closed loop that training moves, at every grid point (`re`, `im`); along the line, those of A + W_in ((1 - s) W_A + s W_B), the closed loop of the mixed readout (not the Jacobian of the mixture of the two models). For the baseline, which moves every eigenvalue: those outside the disc of A_0.

`spectrum.csv` (the RC's runs): the reservoir's eigenvalues, `moved_by_training` where the closed loop moves them; for the baseline, the closed loop's eigenvalues at each training point's model, flagged outside the disc of A_0.

`separatrix.csv`, one row per branch of the origin's unstable manifold and grid point, where the origin is unstable and C+- stable (`applies`): the two orbits that leave the origin at `delta` along its leading unstable direction, followed for up to `horizon_time_units` (`horizon`: the time each was followed, shorter where it diverged) -- `diverged`, `sides` (the side of each maximum of the section's coordinate, R or L), `switches` (changes of side), `late_switches` (those in the last window, the tail a sweep reads), `lambda1`, `chaotic` (not at rest, changing side in that window, and lambda1 above the chaos gate). A branch that leaves the target has `diverged` and is read no further.

`records.csv` (the fully observed RC's runs): the records the models are trained on (`rho`, `start`, `step`, `warm` -- a warm-up row --, `x`, `y`, `z`). The line with x observed: the target's records at the two training points, on its attractor, in its three coordinates (`rho`, `step`, `warm`, `x`, `y`, `z`; the loop is given x alone).

The line's branches (`lorenz_full_branches`): `points.csv`, `fixed_points.csv`, `maxima.csv`, `root_locus.csv` and `separatrix.csv` at the two rho -- the line's rows there -- and, not in the repository, `raw/branches.npz`: each branch in (x, y, z) up to where it diverges.

`train_point_models.csv` and `.json` (the RC's runs with x observed): the two training-point models -- `success`, whether it reproduces its training point, and what that verdict is made of: the label, size (`loop_absx_max`) and exponents (`loop_le1..3`) of its closed loop at the sweep's grid point there, against the target's (`truth_*`), and the valid prediction times (`vpt_*`, in Lyapunov times); the fit, `W_out_norm`, `M = W_out Q` (`M1..`, `M_norm`), the readout's least-squares solve (`readout_*`).

`events.json`, the events along the sweep, scanning upward:

* `origin_stable`: the runs of grid points where the origin is stable; `origin_unstable`: among the grid points that have an origin, the upper one of the first change from stable to unstable (none when the origin is never stable).
* `origin_losses`: every loss of the origin's stability -- `between` (the grid points), `x` (interpolated), and at the upper grid point `multiplier` (real positive, real negative, complex), `continued` (whether the origin there is the fixed point nearest, in the model's state space, to the origin of the lower grid point), `near` (the unsaturated fixed points nearer to the origin, in state space, than `pitchfork_radius` (1) times `state_scale`: name, stability, side along the origin's leading eigenvector, distance) and `kind` -- `pitchfork` (a real multiplier through +1, the origin continued, a stable fixed point near it on each side; no mirror symmetry is asked), `real, one-sided` (stable fixed points near it on one side only), `real, no stable fixed point near`, `real, origin not continued` (another fixed point took the origin's name, a fold say), `flip`, `Hopf`. `pitchfork`, `pitchfork_between`: the first pitchfork.
* `mirror_pair_from`: the first grid point with a C+-.
* `hopf_C+`, `hopf_C-` (`hopf`, both): where the complex pair of C+ / C- crosses the unit circle (interpolated linearly between the two neighbouring grid points where its modulus passes 1; the figures write those two grid points instead); `hopf_C+_kind`, `hopf_C-_kind`: `supercritical` when the orbits that leave the fixed point on its unstable side settle on a periodic orbit around it, `subcritical` otherwise, `undetermined` when they never settle -- read at the first grid point at which they have settled (`hopf_C+_kind_x`, `hopf_C-_kind_x`).
* `chaos_from`: the first grid point whose rank-1 label is chaotic; `leaves_from`: the first one above it whose rank-1 label is `diverged` (see `label` above) -- or, when no grid point is chaotic, the first grid point whose rank-1 label is `diverged`.
* `homoclinic_+`, `homoclinic_-` (`homoclinic`, either): between which grid points the origin's unstable branch towards larger / smaller x starts to go over to the other side (none below, at least one change of side above), read where `separatrix.csv` applies and the branch has not diverged; `branch_chaos_+`, `branch_chaos_-`: the first grid point at which that branch is chaotic instead of coming to rest on C+-.
* `labels`, `fixed_point_class`: the rank-1 label and the fixed point's name at every grid point.
* The fully observed baseline: `moved_count`, the fewest and the most eigenvalues outside the disc of A_0. The line with x observed: `route` (the rank-1 labels along decreasing rho), `route_class` and `route_description` -- `A` the chaos holds between the training points, ends within 1.5 of the target's end of chaos (r_A = 24.06) and is followed by C+- right below it; `C` it ends there but is followed by something else; `C1` it does not end within 1.5 of it; `E` it is lost between the training points --, `route_flags` (what the class is made of: `chaos_down`, `end_of_chaos`, `chaos_free_below`, `below`, `below_fixed_point`, `band`, `upper_limit`).

### The Lorenz groups: a seed study (`seeds`, `seeds_random`)

Each seed is laid out as a run in `outputs/<group>/<run>/s<kk>/<method>/` (not in the repository).

* `seeds.csv`, one row per seed and method: the fit (`fit_max`) and the readouts' ranks, and the events of `events.json` -- of the homoclinic explosion the lowest interval of each branch; the Hopf point of C+ and of C- the study follows (fully observed: the first above the training points, `hopf_C+_above`; x observed: the one nearest the target's 24.74, `hopf_C+_nearest`); how many grid points are chaotic, diverged and unresolved (`n_chaotic`, `n_diverged`, `n_unresolved` -- grid points, unlike the `n_diverged` of points.csv, which counts orbits). With x observed, also whether each training-point model reproduces its training point (`train_point_A_ok`, `train_point_B_ok`), the route's flags, `route_class` and `route`.
* `seeds.json`: the same, with the label at every grid point and the readouts' solves.
* `summary.json`, per method: each event over the seeds (how many seeds have it, median, range, by seed; for `homoclinic_+` and `homoclinic_-`, the upper end of each seed's lowest interval); how many seeds never have a stable origin; how the origin first loses stability; the kind of the Hopf point the study follows. With x observed, also the seeds of each class, those whose two training-point models both reproduce their training points, and the share of class A over all seeds (`rate_all`) and over those (`rate_given_train_point_pass`).
* `train_point_models.csv` (x observed): the two training-point models of every seed.

### The Rossler group: the plane

`plane.csv` (`rossler_plane` runs), one row per point (a, c):

* `label`, `period`, `lambda1..3`, `rank2_label`, `n_attractors`, `n_starts`, `n_diverged`, `n_extensions` (how many times the rollout window was extended before the orbit could be read), as in `points.csv`.
* The census of the two equilibria, P2 (inner) and P1 (outer): `P2_found`, `P2_stable`, `P2_pair_mod` and `P2_pair_arg` (the modulus and argument of its leading complex pair), `P2_real` (its leading real multiplier), `P2_x`, `P2_y`, `P2_z`; the same for P1.
* The mixture: the barycentric weights `w0`, `w1`, `w2`, `sum_abs_w`, `inside` (whether the point lies in the triangle), `moving_eigs` (the eigenvalues training moves). The target: `record` (`leaves` where the target's own orbit from its start diverges: the point is labelled `fixed point` if one of its equilibria is stable -- the record starts outside its basin --, `diverged` otherwise).
* `x_min`, `x_max`, ..., `z_max`: the extent of its attractors, as in `points.csv` (the target's make the box its models are held to).
* `index`: the point's entry in `raw/attractors.npz` (and, for the line c = 5, in `raw/tails.npz`: the rank-1 attractor's orbit in (x, y, z)). `seconds`.

`spectrum.csv` (the mixture): as in the Lorenz groups. `records.csv` (the mixture): the record of the target at each vertex of the triangle (`a`, `c`, `step`, `warm`, `x`, `y`, `z`).

`sections.csv` (`rossler_sections` runs), one row per chaotic point of a plane run (`index`, `a`, `c`: the point and its entry in the plane run's raw/): the first-return map of the section -y at the local minima of y -- `n_points`, `count` (its extrema), `gap`, `thickness`, `kind` (`spiral` 1 extremum, `screw` 2, `funnel` 3 or more; `monotone` none; `banded` when gappy, `scattered` when too thick to be a curve; `diverged`, `no section`).

`curves.json` (`rossler_curves`): the target's Hopf curves of P2 and P1 (`hopf_P2`, `hopf_P1`), its fold and its Zero-Hopf point (analytic); for every plane and corner run, the Hopf crossings of P2 and P1 in its census.

`zh_rc_fixed_points` (`rossler_fixed_points`), the mixture's own fixed points on its corner, every column a followed along c by continuation:

* `fixed_points.csv`, one row per point of a branch: `side` (the equilibrium it stands for, P2 or P1 past the fold), `a`, `c`, `x`, `y`, `z`, `pair_mod`, `pair_arg`, `real`, `rails` (the fraction of units at the rails), `stable`, `heading` (the branch's direction in c).
* `bifurcations.csv`, one row per fold or Hopf point, solved by Newton on its augmented system: `kind`, `side`, the point (`a`, `c`, `x`, `y`, `z`), its multipliers (`pair_mod`, `pair_arg`, `real`), `rails`, `c_start` (where Newton started), `converged`, `residual`.
* `events.json`: per column the Hopf points, the fold, the complex pair's modulus there and why the branch ended (`columns`); the Zero-Hopf point (`zero_hopf`: its (a, c); `zero_hopf_point`: the point with its fixed point and multipliers), solved by Newton on the fold's and the Hopf point's conditions together; `c_window`, the range of c the branches are followed over; `continuation`, the first, largest and smallest steps in c.

## References

1. S. Oishi, H. Yamashita, H. Suzuki, and S. Shirasaka, *[paper title]* (placeholder).
2. S. Oishi, H. Yamashita, H. Suzuki, and S. Shirasaka, "Inducing fast-slow separation enables robust learning of complex dynamics," arXiv:2602.11069 (2026).
3. S. Oishi, H. Yamashita, H. Suzuki, and S. Shirasaka, "Slow-spectrum preshaping for reservoir computing: Attractor reconstruction in attracting submanifolds under partial observation," arXiv:2606.24303 (2026).
4. C. Sparrow, *The Lorenz Equations: Bifurcations, Chaos, and Strange Attractors* (Springer, 1982).
5. E. Bagarinao Jr., K. Pakdaman, T. Nomura, and S. Sato, "Time series-based bifurcation diagram reconstruction," Physica D 130, 211-231 (1999).
6. R. Barrio, F. Blesa, and S. Serrano, "Qualitative analysis of the Rössler equations: Bifurcations of limit cycles and chaotic attractors," Physica D 238, 1087-1100 (2009).
