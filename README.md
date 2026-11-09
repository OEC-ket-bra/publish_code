# rcbif

Code and data behind the paper *"How far can reservoir computing predict routes to chaos?"* (working title).

A reservoir computer is trained on a few time series of a parametrised dynamical system, each at one parameter value, and run as a closed loop. The closed-loop models of the samples are combined as an affine mixture -- two samples give a line, three a plane -- or one model's feedback is scaled by a gain, and the result is swept along its parameter; the bifurcations of the target appear along the sweep although no parameter of the target was given to the model. Every number quoted in the paper is produced by the scripts in this repository and stored under `outputs/<experiment>/metrics/`.

| figure | system | observed | models swept |
| --- | --- | --- | --- |
| Fig. 1 | Lorenz (sigma = 10, beta = 8/3), rho | x, y, z | the records at rho = 10 and 20 mixed along rho (line); the rho = 20 model at feedback gain eps; both over 20 reservoir seeds; the control with a random input layer, the same runs |
| Fig. 2 | Rossler (b = 0.2), the (a, c) plane | x, y, z | the three vertex models of the triangle TA = (0.12, 2), (0.35, 2), (0.12, 7) mixed with barycentric weights (plane); the control with a random input layer |
| Fig. 3 | Lorenz, rho | x only | the models at rho = 25 and 30 mixed along rho (line), and the same pair over 50 reservoir seeds |

## Quick start

```sh
pip install -e ".[plot]"
python scripts/run.py configs/lorenz_full_observe/truth.json          # Fig. 1: the target       (about 20 min with 12 processes)
python scripts/run.py configs/lorenz_full_observe/line.json           # Fig. 1: the line          (about 10 min)
python scripts/run.py configs/lorenz_partial_observe/pair.json        # Fig. 3                    (about 8 min)
python scripts/plot_lorenz_full.py && python scripts/plot_partial_line.py    # figures/lorenz_full_observe/fig1_line.png, figures/lorenz_partial_observe/pair/partial_line.png
```

Each command rewrites the tables of its experiment under `outputs/`; compare them with the committed ones (`git diff outputs/`). Fig. 2 is the longest (the target's plane takes about 2 h); the full list and the run times are below.

## Install

```sh
python -m venv .venv && . .venv/bin/activate      # or your environment of choice
pip install -e .                                   # numpy, scipy
pip install -e ".[plot]"                           # + matplotlib, Pillow, for the figure scripts
```

Python 3.11 or newer. Everything is deterministic given the seeds in the configuration files. Bit-for-bit reproduction of the committed tables needs single-threaded BLAS, which `scripts/run.py` sets (`OMP_NUM_THREADS` = `MKL_NUM_THREADS` = `OPENBLAS_NUM_THREADS` = 1), and the same BLAS kernel, that is, the same CPU family: the readouts are minimum-norm least-squares solutions of nearly rank-deficient systems (see *Training* below), whose small directions amplify differences in rounding. On another machine the tables agree up to the spread of the estimates -- lambda_1 from one orbit varies by about 0.05 at rho = 28 between initial states 1e-12 apart -- and a grid point next to a bifurcation may be read differently. Every `config_snapshot.json` records the CPU, the BLAS NumPy was built against and the BLAS kernel in use.

## Reproduce

One experiment = one configuration file = one command, `python scripts/run.py configs/<group>/<run>.json`, which writes the data only. The figures are drawn afterwards from the committed metrics by separate scripts that recompute nothing.

### Fig. 1 -- Lorenz, fully observed

| experiment | what it computes | figure |
| --- | --- | --- |
| `lorenz_full_observe/line` | the models of the records at rho = 10 and 20, mixed as (1 - s) Phi_A + s Phi_B and read at rho(s) = 0 ... 45 (step 0.1) | `plot_lorenz_full.py` (`fig1_line`), `gif_lorenz_full.py` (the animated sweep: the target's and the RC's orbits overlaid in (x, y, z), the Lorenz map of the z maxima, the closed loop's eigenvalues, the cursor on the bifurcation diagram and the exponents), `plot_lorenz_records.py` (the training records in (x, y, z)) |
| `lorenz_full_observe/truth` | the target along the same grid, read by the same procedure | (laid under the line, and its band in `fig1_line`) |
| `lorenz_full_observe/gain` | the rho = 20 model with its feedback scaled, s -> tanh((A + eps W_in W_out) s + b), eps = 0.80 ... 1.15 (step 0.0025) | `plot_lorenz_full.py` (`fig1_gain`), `gif_lorenz_full.py --run lorenz_full_observe/gain` |
| `lorenz_full_observe/line_random`, `lorenz_full_observe/gain_random` | the control: the line and the gain with a random input layer (W_in dense uniform in [-1, 1], from the second stream of the reservoir seed, each column of norm 0.1 as in the analytic layer; nothing else changed) | `plot_lorenz_full.py --line lorenz_full_observe/line_random --gain lorenz_full_observe/gain_random` (`fig1_line_random`, `fig1_gain_random`), `gif_lorenz_full.py --run lorenz_full_observe/line_random` (and `gain_random`) |
| `lorenz_full_observe_seed/seeds` | the line and the gain over 20 reservoir seeds (A_0 changes, and with it the eigenvectors that make W_in; nothing else), by the same code on subsets of their grids (rho step 0.2, eps step 0.005): the events of every seed; each seed also laid out as a Fig. 1 run in `outputs/lorenz_full_observe_seed/s<kk>/<line or gain>/` (not committed) | `plot_full_seed_routes.py`; per seed `plot_lorenz_full.py --line lorenz_full_observe_seed/s<kk>/line --gain lorenz_full_observe_seed/s<kk>/gain --out lorenz_full_observe_seed/s<kk>`, `gif_lorenz_full.py --run lorenz_full_observe_seed/s<kk>/line --every 1` (likewise `gain`, `line_random`, `gain_random`) |
| `lorenz_full_observe_seed/seeds_random` | the control over the same 20 seeds (A_0 as in `seeds`, W_in random from the same seed), on the grids of `seeds`; each seed laid out in `outputs/lorenz_full_observe_seed/s<kk>/<line_random or gain_random>/` (not committed) | `plot_full_seed_routes.py` (below the analytic seeds in `routes.png`) |

Each run also follows the origin's unstable manifold (the separatrix) and reports where the side it is captured by flips (the homoclinic explosion). The method applies only at the grid points where the model's own mirror pair C+- is there and both of it stable (elsewhere there is no side to be captured on; `separatrix.csv` says `applies` False there), a branch counts as captured only when it stays near one of the pair for the whole last 25 time units, and a flip is read only within one unbroken stretch of such grid points.

### Fig. 2 -- Rossler (a, c) plane

| experiment | what it computes | figure |
| --- | --- | --- |
| `rossler_full_observe/plane_truth` | the target at every point of a 0.02 ... 0.40 (step 0.01) x c 0.1 ... 10 (step 0.1), 3900 points | `plot_rossler_plane.py` |
| `rossler_full_observe/plane_mixture` | the barycentric mixture of the vertex models of TA on the same grid | `plot_rossler_plane.py`; `plot_rossler_clines.py` (the bifurcation diagrams of both planes along lines of the grid, from their maxima: in the c direction at a few values of a, or with `--along a` in the a direction at a few values of c) |
| `rossler_full_observe/zh_truth` | the target's corner at its Zero-Hopf point (0.2, 0.4): a 0.10 ... 0.30 (step 0.005) x c 0.30 ... 1.20 (step 0.02), 1886 points | `plot_rossler_plane.py` (panel (b)) |
| `rossler_full_observe/zh_rc` | the RC's corner: the target's window shifted so that the point where the Hopf crossings of P2 in the mixture's census reach the target's fold (about (0.163, 0.36)) sits where the target's Zero-Hopf point sits in the target's window, and continued downwards in c: a 0.066 ... 0.266 (step 0.005) x c 0.01 ... 1.17 (step 0.02), 2419 points | `plot_rossler_plane.py` (panel (d)) |
| `rossler_full_observe/zh_rc_fixed_points` | the mixture's own fixed points on the RC's corner (the grid of `zh_rc`), tracked downwards in c column by column (Newton with continuation; the fold refined by bisection): every fixed point with its multipliers, per column the Hopf point of the inner fixed point and the fold where its two fixed points annihilate, and the RC's own Zero-Hopf point, where the inner fixed point's complex pair reaches modulus 1 on the fold | `plot_rossler_plane.py` (panel (d): the RC's Hopf curve, fold and Zero-Hopf point) |
| `rossler_full_observe/curves` | the analytic bifurcation curves: the Hopf curves of P2 and P1, the fold c = 2 sqrt(ab), the Zero-Hopf point; and the Hopf crossings of every plane's census | `plot_rossler_plane.py` |
| `rossler_full_observe/line_c4_truth`, `rossler_full_observe/line_c4_mixture` | the line c = 4, a 0.02 ... 0.40 (step 0.002), 191 points (the mixture with the closed loop's eigenvalues) | `plot_rossler_line.py` (the bifurcation diagram, the exponents, the closed loop's eigenvalues along the line), `gif_rossler_line.py` (the animated walk: the two orbits overlaid in (x, y, z), the return map, the closed loop's eigenvalues, the cursor on the bifurcation diagram) |
| `rossler_full_observe/sections_plane_truth`, `..._mixture` | the long first-return maps (Barrio's section) of every chaotic or unresolved point of the two planes, and the kind of each: spiral / screw / funnel (banded or monotone: other) | `plot_rossler_plane.py` (the chaotic points coloured by their kind) |
| `rossler_full_observe/sections_line_c4_truth`, `..._mixture` | the long first-return maps (Barrio's section) of every point of the line c = 4, their kind, and the orbit tails (raw) | `plot_rossler_line.py`, `gif_rossler_line.py`; `plot_rossler_returnmaps.py` (the spiral (0.23, 4) and the screw (0.33, 4) of the line, the funnel (0.38, 3) of the plane) |
| `rossler_full_observe/plane_mixture_random`, `line_c4_mixture_random`, `sections_plane_mixture_random`, `sections_line_c4_mixture_random` | the control: the mixture's plane, its line c = 4 and their sections with a random input layer (as in Fig. 1: W_in dense uniform of the same column norm, from the second stream of the reservoir seed; nothing else changed) | `plot_rossler_plane.py --mixture rossler_full_observe/plane_mixture_random --sections-mixture rossler_full_observe/sections_plane_mixture_random --zh-truth none --zh-mixture none --name planes_random`; `plot_rossler_line.py --model mixture_random` (`line_c4_random`) |

### Fig. 3 -- Lorenz observed through x

| experiment | what it computes | figure |
| --- | --- | --- |
| `lorenz_partial_observe/pair` | the two single models of the pair (rho = 25, 30), then their mixture swept along rho(s) from 13 to 36 (step 0.25) with every detail of the bifurcation diagram | `plot_partial_line.py` (the figure), `gif_partial_line.py` (the animated sweep) |
| `lorenz_partial_observe_seed/seeds` | the same pair over 50 reservoir seeds (the reservoir matrix and the direction of the input layer change, nothing else) on the 0.5 grid from 1 to 36: the two single models of every seed, its route and the route's class, the success rates; each seed also laid out as a pair run in `outputs/lorenz_partial_observe_seed/s<kk>/` (not committed) | `plot_seed_routes.py`; per seed `plot_partial_line.py` / `gif_partial_line.py --experiment lorenz_partial_observe_seed/s<kk>` |

A single model of Fig. 3 trained on the attractor *reproduces* it when its closed loop is chaotic, its |x| stays below 1.25 times the target's largest |x|, its three Lyapunov exponents match the target's (lambda_1 within 0.5-1.6 times the target's, |lambda_2| < 0.2, lambda_3 within 0.4-1.6 times the target's), and it predicts the training interval for at least 2 Lyapunov times (`single.attractor_success`). The *route* of a pair is read downwards from rho_B (`routes.route_class`): class **A** -- the target's route -- when the rank-1 label is chaotic at every grid point between the samples, the chaos ends within 1.5 of the target's 24.06, and the grid point right below its end is a fixed point; **C** when the chaos ends within that tolerance but hands over to something else (a periodic orbit, divergence); **C1** when it does not end within the tolerance; **E** when the chaos between the samples is lost. The Hopf points of C+ and C- are recorded for every seed, not used by the class. The seed study reports the share of class A over all seeds and over the seeds whose two single models both reproduce their attractors.

Add `--smoke` to run a handful of grid points (or two seeds) into `outputs/smoke/<group>/<run>/` and check the pipeline in minutes; `--workers N` overrides the number of processes; `--seed S` and `--strength G` override the reservoir seed and the input strength (outputs `inspect/<group>/<run>_s<S>`, `.../<run>_g<G>`, not committed).

Run times on the machine that produced the committed numbers (AMD Ryzen 9 9950X, 16 cores / 32 threads, Windows 11, Python 3.13, NumPy 2.4, SciPy 1.17), two experiments at a time sharing it, so these are upper bounds; in brackets the number of processes:

| experiment | time | experiment | time |
| --- | --- | --- | --- |
| `lorenz_full_observe/truth` | 22 min (12) | `rossler_full_observe/plane_truth` | 1.8 h (16) |
| `lorenz_full_observe/line` | 9.6 min (12) | `rossler_full_observe/plane_mixture` / `plane_mixture_random` | 87 / 61 min (16) |
| `lorenz_full_observe/gain` | 0.7 min (12) | `rossler_full_observe/zh_truth` | 43 min (16) |
| `lorenz_full_observe/line_random` / `gain_random` | 7.7 / 0.4 min (12) | `rossler_full_observe/zh_rc` / `zh_rc_fixed_points` | 49 / 1.7 min (28 / 14) |
| `lorenz_full_observe_seed/seeds` / `seeds_random` | 76 / 60 min (28) | `rossler_full_observe/line_c4_truth` / `_mixture` / `_mixture_random` | 5.3 / 4.9 / 4.0 min (16) |
| `lorenz_partial_observe/pair` | 7.5 min (16) | `rossler_full_observe/sections_line_c4_truth` / `_mixture` / `_mixture_random` | 2.0 / 3.8 / 1.8 min (16) |
| `lorenz_partial_observe_seed/seeds` | 48 min for 50 seeds (20) | `rossler_full_observe/sections_plane_truth` / `_mixture` / `_mixture_random` | 7.6 / 19 / 1.7 min (16) |

## The protocol

The same conventions serve every experiment; the configuration files only state them.

* **Series.** Every time series is an orbit of the time-dt map of the target's flow (`systems.py`): SciPy's DOP853 step at two fixed substeps per dt, no error control, written out without the solver object (bit for bit the solver's result, `tests/test_basic.py`). dt = 0.02 for Lorenz, 0.05 for Rossler. Series are in physical units.
* **Reservoir.** One construction for every experiment (`reservoir.py`): A_0, N = 300, a symmetric random matrix (uniform weights symmetrised; `reservoir.symmetric_a0`), bias 0.01, scaled to spectral radius 0.1 when the target is fully observed (Fig. 1 and Fig. 2) and 0.5 when only x is observed (Fig. 3); the seed of each run is in its configuration. The input layer depends on what is observed: *fully observed* (Fig. 1, 2), A = A_0 and W_in = g [v_1, v_2, v_3], the eigenvectors of the three most negative eigenvalues of A_0, one per coordinate, with input strength g = 0.1 (`reservoir.build_symmetric`); *x only* (Fig. 3), the two largest eigenvalues of A_0 replaced by the pair e^{+-i pi/32} and W_in in the invariant subspace of that pair and the next eigenvector, column norm 1 (`preshape.build_preshaped`). In both, A Q = Q R holds on the input subspace Q, so the closed loop A + W_in W_out moves exactly three eigenvalues (the root locus). The controls of Fig. 1 and Fig. 2 replace only W_in, by a dense uniform one of the same column norm (`build_symmetric(selection="random")`): it moves every eigenvalue, and its root locus is the set of the closed loop's eigenvalues outside the disc of A_0. The seed studies sweep the reservoir seed (20 seeds in Fig. 1, 50 in Fig. 3; the range is in their configurations).
* **Training.** Teacher forcing from the zero state, a warm-up discarded, and a linear readout with no ridge and no intercept (`readout.fit_readout`); several records of one parameter value share one fit. The readout is the minimum-norm least-squares solution of the system with N zero rows stacked under the design matrix (the ridge system at ridge 0), by `numpy.linalg.lstsq` with NumPy's default cut-off: singular values below eps * max(rows + N, N) times the largest are dropped (`rcond` of `fit_readout`, default None). The design matrix of a short transient is numerically rank-deficient, so the cut-off decides which directions the readout uses; for every model the snapshot (or, in the seed studies, `seeds.json` and `routes.json`) records the training rows, the cut-off, the rank kept, the smallest singular value kept and the largest dropped (relative to the largest) and the largest entry of W_out.
* **Models.** A single model is the closed loop s -> tanh((A + W_in W_out) s + b); a mixture is s -> sum_k w_k tanh((A + W_in W_k) s + b) with sum_k w_k = 1 (`mixing.Loop`): two models along a line, (1 - s, s), read at rho(s) = rho_A + s (rho_B - rho_A); three models on a plane with barycentric weights. The gain model scales the feedback, W_in -> eps W_in (`readout.ClosedLoop`).
* **The measurement at one point** (`sweep.measure_point`, the same for every model and for the target). (1) *Fixed points*: damped Newton from a set of seeds (the origin, a few training states, the target's equilibria pulled back through the readout, points along the observation axis); each is named after the equilibrium it stands for and its multipliers recorded (in Fig. 1, `lorenz_full.namer`: the origin, on the z axis, a mirror pair C+-, or other -- off the z axis with no mirror image -- and only the fixed point nearest the origin is the origin, so that the pair born at the pitchfork is not named the origin while it is still small). (2) *Orbits*: one batched rollout from 8 training states and from +-1e-3 along every unstable direction of every unsaturated fixed point, so coexisting attractors are found rather than assumed away; a tail is *diverged* (not finite, or farther than 10 reaches from the data) or *saturated* (more than half the units at tanh's rails) and set aside. (3) *Attractors*: the remaining tails are grouped by a Chamfer distance and one representative per group is read -- a *fixed point*, or, once the tail has settled, a Lyapunov run and the classifier on the maxima of one coordinate (`classify.py`: chaotic / period-k up to 8 / torus); a tail that has not settled is followed for further windows and, if it still has not, recorded as *unresolved*. (4) The groups are ranked (those reached from the training starts first, then by complexity); the point's label is the **rank-1** attractor's, the others stay in the tables as coexisting attractors. (5) In Fig. 1 and Fig. 3 every chaotic attractor is followed for 4000 time units from up to 8 of its orbits: one that some of them leave -- for a fixed point, a periodic orbit or infinity -- is not an attractor, and the point is read by where its orbits land.
* **Exponents.** One Benettin routine (`analysis.lyapunov_spectrum`) for the loops, the mixtures and the target alike (the target's Jacobian by central differences of its time-dt map, `reference_map.py`). The classifier's gates scale with a constant: lambda_1 of the target at a reference point by the same routine, 0.903649 for Lorenz (rho = 28) and 0.071589 for Rossler ((a, c) = (0.2, 5.7)). `scripts/check_gates.py` recomputes both from the end of the reference point's record (Lorenz over 1000 time units, Rossler over 10000); a recomputation agrees with the constant to the spread of a finite-time estimate.
* **Sweeps and events.** A line is walked away from the samples (down from rho_A, then up); a seed study stops a direction at the first point outside the samples where every orbit diverged. Hopf points are where a fixed point's complex pair crosses |mu| = 1 (linear interpolation between grid points); in Fig. 1, where the origin loses stability (its leading multiplier through 1, scanning upward) is read as a *pitchfork* when the multiplier is real and positive and the two new fixed points next to the origin (nearer to it than any other fixed point at the grid point below) lie on either side of x = 0 and, followed up the sweep to the first grid point where the pair reaches 5% of the reach, are mirror images of each other within 5% of the pair's size -- an *asymmetric pitchfork* when they are not (just past the loss the pair is small, and a model's small, fixed breach of x -> -x would look large beside it); the *end of chaos* going down from rho_A is the lowest grid point at which a chaotic attractor still exists (rank 1 or coexisting); the route of a line is the run-length encoding of the rank-1 label (`routes.py`).

| | Fig. 1 (Lorenz, x y z) | Fig. 2 (Rossler, x y z) | Fig. 3 (Lorenz, x) |
| --- | --- | --- | --- |
| records | four orbits from (+-1, +-1, 0) and (+-1, +-1, 10), warm-up 50 + 500 rows each, nothing else discarded | one orbit from (0.5, 0, 0), warm-up 100 + 6000 rows (6000 more to check) | the attractor from (1, 1, 1) after 400 time units, warm-up 1000 + 2000 rows; in the fixed-point regime the transients from (1, 1, 1) and (-1, -1, 1) |
| input layer | 3 lowest eigenvectors of A_0, strength 0.1 | 3 lowest eigenvectors of A_0, strength 0.1 | preshaped, strength 1 |
| windows (steps) | rollout 6000 (last 4500 read), Lyapunov 4000, up to 16 more windows | rollout 15231 (last 7615 read), Lyapunov 20309, up to 3 more windows | rollout 6000 (last 4500 read), Lyapunov 4000, up to 16 more windows |
| section | maxima of z | maxima of x | maxima of x |
| gate lambda_1 | 0.903649 | 0.071589 | 0.903649 |

Target reference values: Lorenz -- the pitchfork at rho = 1, the homoclinic explosion at 13.926, the chaotic attractor down to 24.06, the subcritical Hopf of C+- at 24.7368. Rossler (b = 0.2) -- the fold c = 2 sqrt(a b), the Hopf curves of the equilibria P1 (outer) and P2 (inner), the Zero-Hopf point (0.2, 0.4).

## What is where

The runs are grouped by figure, `configs/<group>/<run>.json` -> `outputs/<group>/<run>/` -> `figures/<group>/`:

| group | runs | committed |
| --- | --- | --- |
| `lorenz_full_observe` | Fig. 1: `truth`, `line`, `gain`; the control `line_random`, `gain_random` | `metrics/` |
| `lorenz_full_observe_seed` | Fig. 1 over reservoir seeds: `seeds` and its control `seeds_random` (the tables), `s<kk>/line`, `s<kk>/gain`, `s<kk>/line_random`, `s<kk>/gain_random` (each seed laid out as a Fig. 1 run) | `seeds/metrics/`, `seeds_random/metrics/` only |
| `rossler_full_observe` | Fig. 2: `plane_truth`, `plane_mixture`, `curves`, `zh_truth`, `zh_rc`, `zh_rc_fixed_points`, `line_c4_truth`, `line_c4_mixture`, `sections_plane_*`, `sections_line_c4_*`; the control `plane_mixture_random`, `line_c4_mixture_random` and their sections | `metrics/` |
| `lorenz_partial_observe` | Fig. 3: `pair` | `metrics/` |
| `lorenz_partial_observe_seed` | Fig. 3 over reservoir seeds: `seeds` (the tables), `s<kk>` (each seed laid out as a pair run) | `seeds/metrics/` only |

`outputs/smoke/` (`--smoke`), `outputs/inspect/` (`--seed`, `--strength`) and `outputs/explore/` are never committed. A figure of one run goes to `figures/<group>/<run>/`, a figure that joins several runs to `figures/<group>/`.

```text
configs/<group>/    one JSON file per run, <run>.json
scripts/run.py      runs an experiment from a config (data only)
scripts/plot_*.py, gif_*.py   the figures, from the committed metrics (and raw/ for the orbits of the animations)
scripts/check_gates.py        recomputes the two lambda_1 gates
src/rcbif/
  systems.py        Lorenz and Rossler: vector fields, Jacobians, equilibria; the time-dt map (fixed-step DOP853)
  reservoir.py      the common reservoir A_0, the full-observation input layer (and its random control), the Reservoir container
  preshape.py       the preshaped reservoir of Fig. 3
  readout.py        driving, the least-squares readout, the closed loop of one readout at a gain eps (ClosedLoop)
  mixing.py         the affine combination of closed-loop models (Loop): rollouts, exponents, Newton, seeds
  sweep.py          measure_point: the one measurement of a point (fixed points, orbits, attractors, ranking, the long-transient test)
  analysis.py       Newton fixed points, Jacobians, the one Benettin routine
  classify.py       the Poincare section at the maxima of one coordinate, the period counter, the orbit label
  windows.py        the measurement budgets of a rollout
  reference_map.py  the target's time-dt map with the same interface as a loop (its exponents and fixed points)
  lorenz_full.py    Fig. 1: records, the line, the gain, the target, and the events of a sweep (origin, pitchfork, Hopf, homoclinic)
  rossler_ac.py     Fig. 2: conventions, records, the readout of one point
  rossler_plane.py  Fig. 2: the plane and paths, the triangle's mixture, the census of P1 / P2, sections and extrema counts, curves
  lorenz_x.py       Fig. 3: the x-only conventions, the target's events and exponents
  single.py, line.py, routes.py   Fig. 3: single models, the line and its events, the route classes
  experiments/      what scripts/run.py runs: lorenz_full_observe.py (Fig. 1), rossler_full_observe.py (Fig. 2), lorenz_partial_observe.py (Fig. 3)
  io.py             configurations, output directories, provenance (config snapshot, git commit and trees, environment)
outputs/<group>/<run>/metrics/   committed: config_snapshot.json and the tables
outputs/<group>/<run>/raw/       not tracked: reservoirs, readouts, orbits
tests/test_basic.py             fast checks (python -m pytest tests)
```

Every `metrics/` directory holds `config_snapshot.json`: the configuration, the git commit the run started at and the git hashes of `src/`, `configs/` and `scripts/run.py` there (they name the code that made the tables by its content), the environment (Python, NumPy, SciPy, the platform, the CPU, the BLAS), and what the run derived (the conventions, the readouts' solves). The tables:

* `lorenz_full` runs (Fig. 1): `points.csv` (one row per grid point: the rank-1 label and its exponents, `fixed_point_class` -- the name of the rank-1 fixed point --, the counts, `reach`), `fixed_points.csv` (every fixed point: name, stability, readout, the leading multipliers `mu1_re`, `mu1_im`), `maxima.csv` (the z maxima of the rank-1 attractor), `root_locus.csv` (the moving eigenvalues), `separatrix.csv`, `events.json` (`origin_stable`, the runs of grid points where the origin is stable; `origin_losses`, every loss of its stability and how -- for a pitchfork, where the pair was judged, its size and its asymmetry --; `pitchfork` and `pitchfork_asymmetry`; the Hopf points; `homoclinic`; the label and `fixed_point_class` at every grid point); for the line and the gain also `spectrum.csv` (the reservoir's eigenvalues, flagged where the closed loop moves them; for the random control, the closed loop's eigenvalues at each sample's model, flagged outside the disc of A_0, and `root_locus.csv` the eigenvalues outside that disc at every point) and `records.csv` (the records the models are trained on, the warm-up rows flagged). Of a `lorenz_full_observe_seed/seeds` run: `seeds.csv` (one row per seed and sweep: the events, with where the origin is stable, how it loses stability, the pitchfork and its pair's asymmetry, the readouts' ranks), `seeds.json` (the same with the label of every grid point and the readouts' solves), `summary.json` (each event over the seeds).
* `rossler_plane` runs (Fig. 2): `plane.csv` (one row per point: label, exponents, counts, the census of P1 and P2, for the mixture the weights and the moving eigenvalues); on a path `maxima.csv`; for the mixture `spectrum.csv` (the reservoir's eigenvalues flagged where the closed loop moves them; for the random control, the closed loop's eigenvalues at each vertex model, flagged outside the disc of A_0). `rossler_sections`: `sections.csv` (extrema counts and kind). `rossler_curves`: `curves.json`. `rossler_fixed_points`: `fixed_points.csv`, `events.csv` / `events.json`.
* `pair` runs (Fig. 3): `points.csv` (one row per grid point: the rank-1 label, how many starts, how many diverged / saturated, how many attractors), `attractors.csv` (one row per attractor: rank, label, exponents, period, how many orbits landed on it and from where), `maxima.csv`, `fixed_points.csv`, `root_locus.csv`, `truth.csv`, `spectrum.csv`, `single_models.csv/json` (the checks of the two single models), `events.json` (the Hopf points, the end of chaos, the route and its class). Of a `seeds` run: `routes.csv/json` (every seed: the verdicts of its single models, the Hopf points, the end of chaos and the label right below it, the route and its class), `single_models.csv` (every seed's two single models: the verdict and the quantities it is made of), `summary.json` (the seeds of each class; the seeds whose two single models both reproduce their attractors; the share of class A over all seeds and over those; the Hopf points and the end of chaos over the seeds).
