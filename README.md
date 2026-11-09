# rcbif

Code and data behind the paper *"How far can reservoir computing predict routes to chaos?"* (working title).

A reservoir computer is trained on a few time series of a parametrised dynamical system, each at one parameter value, and run as a closed loop. The closed-loop models of the samples are combined as an affine mixture -- two samples give a line, three a plane -- or one model's feedback is scaled by a gain, and the result is swept along its parameter; the bifurcations of the target appear along the sweep although no parameter of the target was given to the model. Every number quoted in the paper is produced by the scripts in this repository and stored under `outputs/<experiment>/metrics/`.

Three experiments, one protocol:

| figure | system | observed | models swept |
| --- | --- | --- | --- |
| Fig. 1 | Lorenz (sigma = 10, beta = 8/3), rho | x, y, z | the records at rho = 10 and 20 mixed along rho (line); the rho = 20 model at feedback gain eps; both over 20 reservoir seeds; the control with a random input layer, the same runs |
| Fig. 2 | Rossler (b = 0.2), the (a, c) plane | x, y, z | the three vertex models of the triangle TA = (0.12, 2), (0.35, 2), (0.12, 7) mixed with barycentric weights (plane) |
| Fig. 3 | Lorenz, rho | x only | the models at rho = 25 and 30 mixed along rho (line), the same pair over 20 reservoir seeds, and every pair of 28 single models along rho |

## Install

```sh
python -m venv .venv && . .venv/bin/activate      # or your environment of choice
pip install -e .                                   # numpy, scipy
pip install -e ".[plot]"                           # + matplotlib, Pillow, for the figure scripts
```

Python 3.11 or newer. Everything is deterministic given the seeds in the configuration files; bit-for-bit reproduction needs single-threaded BLAS, which `scripts/run.py` sets (`OMP_NUM_THREADS` = `MKL_NUM_THREADS` = `OPENBLAS_NUM_THREADS` = 1).

## Reproduce

One experiment = one configuration file = one command, `python scripts/run.py configs/<group>/<run>.json`, which writes the data only. The figures are drawn afterwards from the committed metrics by separate scripts that recompute nothing.

**Fig. 1 -- Lorenz, fully observed**

| experiment | what it computes | figure |
| --- | --- | --- |
| `lorenz_full_observe/line` | the models of the records at rho = 10 and 20, mixed as (1 - s) Phi_A + s Phi_B and read at rho(s) = 0 ... 45 (step 0.1) | `plot_lorenz_full.py` (`fig1_line`), `gif_lorenz_full.py` (the animated sweep: the target's and the RC's orbits overlaid in (x, y, z), the Lorenz map of the z maxima, the closed loop's eigenvalues, the cursor on the bifurcation diagram and the exponents), `plot_lorenz_records.py` (the training records in (x, y, z)) |
| `lorenz_full_observe/truth` | the target along the same grid, read by the same procedure | (laid under the line) |
| `lorenz_full_observe/gain` | the rho = 20 model with its feedback scaled, s -> tanh((A + eps W_in W_out) s + b), eps = 0.80 ... 1.15 (step 0.0025) | `plot_lorenz_full.py` (`fig1_gain`), `gif_lorenz_full.py --run lorenz_full_observe/gain` |
| `lorenz_full_observe_seed/seeds` | the line and the gain over reservoir seeds 1-20 (A_0 changes, and with it the eigenvectors that make W_in; nothing else), by the same code on subsets of their grids (rho step 0.2, eps step 0.005): the events of every seed; each seed also laid out as a Fig. 1 run in `outputs/lorenz_full_observe_seed/s<kk>/<line or gain>/` (not committed) | `plot_full_seed_routes.py`; per seed `plot_lorenz_full.py --line lorenz_full_observe_seed/s<kk>/line --gain lorenz_full_observe_seed/s<kk>/gain --out lorenz_full_observe_seed/s<kk>`, `gif_lorenz_full.py --run lorenz_full_observe_seed/s<kk>/line --every 1` (likewise `gain`, `line_random`, `gain_random`; `figures/lorenz_full_observe_seed/s<kk>_<run>.gif`) |
| `lorenz_full_observe/line_random`, `lorenz_full_observe/gain_random` | the control: the line and the gain with a random input layer (W_in dense uniform in [-1, 1], from the second stream of the reservoir seed, each column of norm 0.1 as in the analytic layer; nothing else changed) | `plot_lorenz_full.py --line lorenz_full_observe/line_random --gain lorenz_full_observe/gain_random` (`fig1_line_random`, `fig1_gain_random`), `gif_lorenz_full.py --run lorenz_full_observe/line_random` (and `gain_random`; `line_random.gif`, `gain_random.gif`) |
| `lorenz_full_observe_seed/seeds_random` | the control over reservoir seeds 1-20 (A_0 as in `seeds`, W_in random from the same seed), on the grids of `seeds`; each seed laid out in `outputs/lorenz_full_observe_seed/s<kk>/<line_random or gain_random>/` (not committed) | `plot_full_seed_routes.py` (below the analytic seeds in `routes.png`) |

Each run also follows the origin's unstable manifold (the separatrix) and reports where the side it is captured by flips (the homoclinic explosion). The method applies only at the grid points where the model's own mirror pair C+- is there and both of it stable (elsewhere there is no side to be captured on; `separatrix.csv` says `applies` False there), a branch counts as captured only when it stays near one of the pair for the whole last 25 time units, and a flip is read only within one unbroken stretch of such grid points. The committed tables of the Fig. 1 groups predate this rule (their snapshots name the commit) and still hold flips on the chaotic side, where a branch that happened to end near C+- was counted as captured; the first flip of the representative runs is unaffected.

**Fig. 2 -- Rossler (a, c) plane**

| experiment | what it computes | figure |
| --- | --- | --- |
| `rossler_full_observe/plane_truth` | the target at every point of a 0.02 ... 0.40 (step 0.01) x c 0.1 ... 10 (step 0.1), 3900 points | `plot_rossler_plane.py` |
| `rossler_full_observe/plane_mixture` | the barycentric mixture of the vertex models of TA on the same grid | `plot_rossler_plane.py`; `plot_rossler_clines.py` (the bifurcation diagrams of both planes along lines of the grid, from their maxima: in the c direction at a few values of a, or with `--along a` in the a direction at a few values of c) |
| `rossler_full_observe/zh_truth` | the target's corner at its Zero-Hopf point (0.2, 0.4): a 0.10 ... 0.30 (step 0.005) x c 0.30 ... 1.20 (step 0.02), 1886 points | `plot_rossler_plane.py` (panel (b)) |
| `rossler_full_observe/zh_rc` | the RC's corner: the same window shifted so that the point where the Hopf crossings of P2 in its census reach the target's fold (about (0.163, 0.36); set at seed 0, and seed 1's point lies within 0.002 of it) sits where the target's Zero-Hopf point sits in the target's window, and continued downwards in c: a 0.066 ... 0.266 (step 0.005) x c 0.01 ... 1.17 (step 0.02), 2419 points | `plot_rossler_plane.py` (panel (d)) |
| `rossler_full_observe/zh_rc_fixed_points` | the mixture's own fixed points on the RC's corner (the grid of `zh_rc`), tracked downwards in c column by column (Newton with continuation; the fold refined by bisection): every fixed point with its multipliers, per column the Hopf point of the inner fixed point and the fold where its two fixed points annihilate, and the RC's own Zero-Hopf point, where the inner fixed point's complex pair reaches modulus 1 on the fold: (0.199, 0.112) against the target's (0.2, 0.4) | `plot_rossler_plane.py` (panel (d): the RC's Hopf curve, fold and Zero-Hopf point) |
| `rossler_full_observe/curves` | the analytic bifurcation curves: the Hopf curves of P2 and P1, the fold c = 2 sqrt(ab), the Zero-Hopf point | `plot_rossler_plane.py` |
| `rossler_full_observe/line_c4_truth`, `rossler_full_observe/line_c4_mixture` | the line c = 4, a 0.02 ... 0.40 (step 0.002), 191 points (the mixture with the reservoir's spectrum) | `plot_rossler_line.py` (the bifurcation diagram, the exponents, the closed loop's eigenvalues along the line), `gif_rossler_line.py` (the animated walk: the two orbits overlaid in (x, y, z), the return map, the closed loop's eigenvalues, the cursor on the bifurcation diagram) |
| `rossler_full_observe/sections_plane_truth`, `..._mixture` | the long first-return maps (Barrio's section) of every chaotic or unresolved point of the two planes, and the kind of each: spiral / screw / funnel (banded or monotone: other) | `plot_rossler_plane.py` (the chaotic points coloured by their kind) |
| `rossler_full_observe/sections_line_c4_truth`, `..._mixture` | the long first-return maps (Barrio's section) of every point of the line c = 4, their kind, and the orbit tails (raw) | `plot_rossler_line.py`, `gif_rossler_line.py`; `plot_rossler_returnmaps.py` (the spiral (0.23, 4) and the screw (0.33, 4) of the line, the funnel (0.38, 3) of the plane) |
| `rossler_full_observe_check/models`, `rossler_full_observe_check/models_grid` | one single model per point (11 points; a coarse grid of 414) for the choice of the input strength | -- (tables) |

**Fig. 3 -- Lorenz observed through x**

| experiment | what it computes | figure |
| --- | --- | --- |
| `lorenz_partial_observe/pair` | the two single models of the pair (rho = 25, 30), then their mixture swept along rho(s) from 13 to 36 (step 0.25) with every detail of the bifurcation diagram | `plot_partial_line.py` (the figure), `gif_partial_line.py` (the animated sweep) |
| `lorenz_partial_observe_seed/seeds` | the same pair over reservoir seeds 1-20 (the reservoir matrix and the direction of the input layer change, nothing else) on the 0.5 grid from 1 to 36: the route of every seed, its class, the success rate; each seed also laid out as a pair run in `outputs/lorenz_partial_observe_seed/s<kk>/` (not committed) | `plot_seed_routes.py`; per seed `plot_partial_line.py` / `gif_partial_line.py --experiment lorenz_partial_observe_seed/s<kk>` |
| `lorenz_partial_observe/models` | one single model at each of 28 values of rho from 5 to 40, with its reproduction checks | -- (tables) |
| `lorenz_partial_observe/pairs` | every pair of the successful models of `lorenz_partial_observe/models` (28 of 28: 378 pairs), mixed and swept along rho(s) on the 0.5 grid from 1 to 36 with the same measurement as `lorenz_partial_observe/pair` (the grid of `lorenz_partial_observe_seed/seeds`): the events and the route class of every pair, by category (both samples below the target's attractor at 24.06, one on each side, both above); the committed tables are of the seed-0 models (`models_snapshot` in their snapshot) | -- (tables) |

**Fig. 1 and Fig. 2 at spectral radius 0.01** (A_0 scaled to 0.01 instead of 0.1; nothing else changes)

| experiment | what it computes | figure |
| --- | --- | --- |
| `lorenz_full_observe_sr001/line`, `.../gain`, `.../line_random`, `.../gain_random` | the four RC runs of Fig. 1 (the target's, `lorenz_full_observe/truth`, holds no reservoir and is reused) | `plot_lorenz_full.py --line lorenz_full_observe_sr001/line --gain lorenz_full_observe_sr001/gain --out lorenz_full_observe_sr001` (and the same with `_random`) |
| `lorenz_full_observe_sr001_seed/seeds`, `.../seeds_random` | the seed study and its control, on the grids of `lorenz_full_observe_seed`; each seed laid out in `outputs/lorenz_full_observe_sr001_seed/s<kk>/` (not committed) | `plot_full_seed_routes.py --experiments "lorenz_full_observe_sr001_seed/seeds lorenz_full_observe_sr001_seed/seeds_random"` |
| `rossler_full_observe_sr001/plane_mixture`, `line_c4_mixture`, `sections_plane_mixture`, `sections_line_c4_mixture`, `zh_rc`, `zh_rc_fixed_points`, `curves` | the mixture's runs of Fig. 2 (the target's -- `plane_truth`, `zh_truth`, `line_c4_truth` and their sections -- hold no reservoir and are reused from `rossler_full_observe`); `zh_rc` on the window of radius 0.1, which radius 0.5 also used | `plot_rossler_plane.py` with every run named and `--out rossler_full_observe_sr001`; `plot_rossler_line.py --group rossler_full_observe_sr001 --truth-group rossler_full_observe`, likewise `gif_rossler_line.py`, `plot_rossler_returnmaps.py` |
| `rossler_full_observe_sr001_check/models`, `.../models_grid` | the single models of `rossler_full_observe_check` at this radius | -- (tables) |

Add `--smoke` to run a handful of grid points (or two seeds) into `outputs/smoke/<group>/<run>/` and check the pipeline in minutes; `--workers N` overrides the number of processes; `--seed S` and `--strength G` override the reservoir seed and the input strength (outputs `inspect/<group>/<run>_s<S>`, `.../<run>_g<G>`, not committed).

Run times on the machine that produced the committed numbers (AMD Ryzen 9 9950X, 16 cores / 32 threads, Windows 11, Python 3.13, NumPy 2.4, SciPy 1.17), with other experiments often sharing it, so these are upper bounds; in brackets the number of processes:

| experiment | time | experiment | time |
| --- | --- | --- | --- |
| `lorenz_full_observe/line` | 7.2 min (14) | `rossler_full_observe/line_c4_truth` / `_mixture` | 3.3 / 3.5 min (16) |
| `lorenz_full_observe/truth` | 19 min (12) | `rossler_full_observe/sections_line_c4_truth` / `_mixture` | 1.2 / 2.5 min (16) |
| `lorenz_full_observe/gain` | 1.5 min (6) | `rossler_full_observe/sections_plane_truth` / `_mixture` | 8 / 15 min (16) |
| `lorenz_full_observe_seed/seeds` / `seeds_random` | 75 / 60 min (28) | `rossler_full_observe_check/models` / `_grid` | 0.5 min (24) / 10 min (28) |
| `rossler_full_observe/plane_truth` | 2.2 h (8) | `lorenz_partial_observe/pair` | 4.0 min (16) |
| `rossler_full_observe/plane_mixture` | 76 min (24) | `lorenz_partial_observe_seed/seeds` | 27 min (18) |
| `rossler_full_observe/zh_truth` / `_mixture` | 66 / 66 min (12) | `lorenz_partial_observe/models` | 1.7 min (6) |
| `rossler_full_observe/zh_rc` | 51 min (28) | `rossler_full_observe/zh_rc_fixed_points` | 1.4 min (14) |
| `lorenz_full_observe/line_random` / `gain_random` | 5.4 / 1.0 min (20 / 8) | `lorenz_partial_observe/pairs` | 2.9 h (30) |
| `lorenz_full_observe_sr001/line` / `gain` | 7.8 / 2.0 min (14 / 6) | `lorenz_full_observe_sr001/line_random` / `gain_random` | 12.5 / 2.6 min (8 / 4) |
| `lorenz_full_observe_sr001_seed/seeds` / `seeds_random` | 63 / 69 min (28) | `rossler_full_observe_sr001/plane_mixture` / `sections_plane_mixture` | 71 / 10 min (24 / 16) |
| `rossler_full_observe_sr001/line_c4_mixture` / `sections_line_c4_mixture` | 3.4 / 2.5 min (16) | `rossler_full_observe_sr001/zh_rc` / `zh_rc_fixed_points` | 50 / 1.4 min (28 / 14) |
| `rossler_full_observe_sr001_check/models` / `_grid` | 0.4 / 9.4 min (24 / 28) | | |

## The protocol

The same conventions serve every experiment; the configuration files only state them.

* **Series.** Every time series is an orbit of the time-dt map of the target's flow (`systems.py`): SciPy's DOP853 step at two fixed substeps per dt, no error control, written out without the solver object (bit for bit the solver's result, `tests/test_basic.py`). dt = 0.02 for Lorenz, 0.05 for Rossler. Series are in physical units.
* **Reservoir.** One construction for every experiment: A_0, N = 300, a symmetric random matrix (`preshape.symmetric_a0`); the paper's representative realization is seed 1 for Fig. 1 and Fig. 2 (`lorenz_full_observe`, `rossler_full_observe`, `rossler_full_observe_check`; the `_sr001` groups and `lorenz_full_observe_check` are still of seed 0 until rerun) and seed 0 for Fig. 3 (`lorenz_partial_observe/pair`, `models`, and `pairs`, which is built on the models' tables); bias 0.01, scaled to spectral radius 0.1 when the target is fully observed (Fig. 1 and Fig. 2; 0.01 in the `_sr001` groups) and 0.5 when only x is observed (Fig. 3). The input layer depends on what is observed: *fully observed* (Fig. 1, 2), A = A_0 and W_in = g [v_1, v_2, v_3], the eigenvectors of the three most negative eigenvalues of A_0, one per coordinate, with input strength g = 0.1 (`preshape.build_symmetric`); *x only* (Fig. 3), the two largest eigenvalues of A_0 replaced by the pair e^{+-i pi/32} and W_in in the invariant subspace of that pair and the next eigenvector, column norm 1 (`preshape.build_preshaped`). In both, A Q = Q R holds on the input subspace Q, so the closed loop A + W_in W_out moves exactly three eigenvalues (the root locus). The control of Fig. 1 replaces only W_in, by a dense uniform one of the same column norm (`build_symmetric(selection="random")`): it moves every eigenvalue, and its root locus is the set of the closed loop's eigenvalues outside the disc of A_0. The seed studies sweep the reservoir seed over 1-20 (`"seeds": [1, 20]` in their configurations); their committed tables (`lorenz_full_observe_seed`, `lorenz_full_observe_sr001_seed`, `lorenz_partial_observe_seed`) are still of seeds 0-19, run before the sweep was moved, and their snapshots say so.
* **Training.** Teacher forcing from the zero state, a warm-up discarded, a least-squares readout with no ridge and no intercept (`readout.py`); several records of one parameter value share one fit.
* **Models.** A single model is the closed loop s -> tanh((A + W_in W_out) s + b); a mixture is s -> sum_k w_k tanh((A + W_in W_k) s + b) with sum_k w_k = 1 (`mixing.Loop`): two models along a line, (1 - s, s), read at rho(s) = rho_A + s (rho_B - rho_A); three models on a plane with barycentric weights. The gain model scales the feedback, W_in -> eps W_in.
* **The measurement at one point** (`sweep.measure_point`, the same for every model and for the target). (1) *Fixed points*: damped Newton from a set of seeds (the origin, a few training states, the target's equilibria pulled back through the readout, points along the observation axis); each is named after the equilibrium it stands for and its multipliers recorded (in Fig. 1, `lorenz_full.namer`: the origin, on the z axis, a mirror pair C+-, or other -- off the z axis with no mirror image -- and only the fixed point nearest the origin is the origin, so that the pair born at the pitchfork is not named the origin while it is still small). (2) *Orbits*: one batched rollout from 8 training states and from +-1e-3 along every unstable direction of every unsaturated fixed point, so coexisting attractors are found rather than assumed away; a tail is *diverged* (not finite, or farther than 10 reaches from the data) or *saturated* (more than half the units at tanh's rails) and set aside. (3) *Attractors*: the remaining tails are grouped by a Chamfer distance and one representative per group is read -- a *fixed point*, or, once the tail has settled, a Lyapunov run and the classifier on the maxima of one coordinate (`classify.py`: chaotic / period-k up to 8 / torus); a tail that has not settled is followed for further windows and, if it still has not, recorded as *unresolved*. (4) The groups are ranked (those reached from the training starts first, then by complexity); the point's label is the **rank-1** attractor's, the others stay in the tables as coexisting attractors. (5) In Fig. 1 and 3 (4000 time units) every chaotic attractor is followed for a long time from up to 8 of its orbits: one whose orbits leave it for a fixed point, a periodic orbit or infinity is reported as *transient chaos* with the lifetimes, not as an attractor; the figures do not draw it.
* **Exponents.** One Benettin routine (`analysis.lyapunov_spectrum`) for the loops, the mixtures and the target alike (the target's Jacobian by central differences of its time-dt map, `reference_map.py`). The classifier's gates scale with a constant: lambda_1 of the target at a reference point by the same routine, 0.903649 for Lorenz (rho = 28), 0.071589 for Rossler ((a, c) = (0.2, 5.7)); `scripts/check_gates.py` recomputes both.
* **Sweeps and events.** A line is walked away from the samples (down from rho_A, then up); a seed study stops a direction at the first point outside the samples where every orbit diverged. Hopf points are where a fixed point's complex pair crosses |mu| = 1 (linear interpolation between grid points); in Fig. 1, where the origin loses stability (its leading multiplier through 1, scanning upward) is read as a *pitchfork* when the multiplier is real and positive and the two new fixed points next to the origin (nearer to it than any other fixed point at the grid point below) lie on either side of x = 0 and, followed up the sweep to the first grid point where the pair reaches 5% of the reach, are mirror images of each other within 5% of the pair's size -- an *asymmetric pitchfork* when they are not (just past the loss the pair is small, and a model's small, fixed breach of x -> -x would look large beside it: judged at the first grid point instead, the same model's pitchfork read differently on the gain's two grids); the *end of chaos* going down from rho_A is the lowest grid point at which a chaotic attractor still exists (rank 1 or coexisting); the route of a line is the run-length encoding of the rank-1 label (`routes.py`).

| | Fig. 1 (Lorenz, x y z) | Fig. 2 (Rossler, x y z) | Fig. 3 (Lorenz, x) |
| --- | --- | --- | --- |
| records | four orbits from (+-1, +-1, 0) and (+-1, +-1, 10), warm-up 50 + 500 rows each, nothing else discarded | one orbit from (0.5, 0, 0), warm-up 100 + 6000 rows (6000 more to check) | the attractor from (1, 1, 1) after 400 time units, warm-up 1000 + 2000 rows; in the fixed-point regime the transients from (1, 1, 1) and (-1, -1, 1) |
| input layer | 3 lowest eigenvectors of A_0, strength 0.1 | 3 lowest eigenvectors of A_0, strength 0.1 | preshaped, strength 1 |
| windows (steps) | rollout 6000 (last 4500 read), Lyapunov 4000, up to 16 more windows | rollout 15231 (last 7615 read), Lyapunov 20309, up to 3 more windows | rollout 6000 (last 4500 read), Lyapunov 4000, up to 16 more windows |
| section | maxima of z | maxima of x | maxima of x |
| gate lambda_1 | 0.903649 | 0.071589 | 0.903649 |

Target reference values: Lorenz -- the pitchfork at rho = 1, the homoclinic explosion at 13.926, the chaotic attractor down to 24.06, the subcritical Hopf of C+- at 24.7368. Rossler (b = 0.2) -- the fold c = 2 sqrt(a b), the Hopf curves of the equilibria P1 (outer) and P2 (inner), the Zero-Hopf point (0.2, 0.4).

## What is where

The runs are grouped by figure and purpose, `configs/<group>/<run>.json` -> `outputs/<group>/<run>/` -> `figures/<group>/`:

| group | runs | committed |
| --- | --- | --- |
| `lorenz_full_observe` | Fig. 1, the paper's runs: `truth`, `line`, `gain`; the control `line_random`, `gain_random` | `metrics/` |
| `lorenz_full_observe_seed` | Fig. 1 over reservoir seeds: `seeds` and its control `seeds_random` (the tables), `s<kk>/line`, `s<kk>/gain`, `s<kk>/line_random`, `s<kk>/gain_random` (each seed laid out as a Fig. 1 run) | `seeds/metrics/`, `seeds_random/metrics/` only |
| `lorenz_full_observe_check` | the choice of the input strength (`line`, `gain`, run with `--strength`) | nothing (`outputs/inspect/`) |
| `rossler_full_observe` | Fig. 2: `plane_truth`, `plane_mixture`, `curves`, `zh_truth`, `zh_rc`, `zh_rc_fixed_points`, `line_c4_truth`, `line_c4_mixture`, `sections_plane_*`, `sections_line_c4_*` | `metrics/` |
| `rossler_full_observe_check` | the choice of the input strength: `models`, `models_grid` | `metrics/` |
| `lorenz_partial_observe` | Fig. 3: `pair`, `models`, `pairs` | `metrics/` |
| `lorenz_partial_observe_seed` | Fig. 3 over reservoir seeds: `seeds` (the tables), `s<kk>` (each seed laid out as a pair run) | `seeds/metrics/` only |

`outputs/smoke/` (`--smoke`), `outputs/inspect/` (`--seed`, `--strength`) and `outputs/explore/` are never committed. The `_check` groups are working checks, not part of the final set. A figure of one run goes to `figures/<group>/<run>/`, a figure that joins several runs to `figures/<group>/`.

```text
configs/<group>/    one JSON file per run, <run>.json
scripts/run.py      runs an experiment from a config (data only)
scripts/plot_*.py, gif_*.py   the figures, from the committed metrics (and raw/ for the orbits of the animations)
scripts/check_gates.py        recomputes the two lambda_1 gates
src/rcbif/
  systems.py        Lorenz and Rossler: vector fields, Jacobians, equilibria; the time-dt map (fixed-step DOP853)
  preshape.py       the common reservoir A_0, the full-observation input layer, the preshaped reservoir of Fig. 3
  readout.py        driving, the least-squares readout, the closed loop W_cl = A + W_in W_out
  mixing.py         the affine combination of closed-loop models (Loop): rollouts, exponents, Newton, seeds
  sweep.py          measure_point: the one measurement of a point (fixed points, orbits, attractors, ranking, transients)
  analysis.py       spectra, Newton fixed points, Jacobians, the one Benettin routine
  classify.py       the Poincare section at the maxima of one coordinate, the period counter, the orbit label
  windows.py        the measurement budgets of a rollout
  reference_map.py  the target's time-dt map with the same interface as a loop (its exponents and fixed points)
  lorenz_full.py    Fig. 1: records, the line, the gain, the target
  rossler_ac.py     Fig. 2: conventions, records, single models, the measurement of one point
  rossler_plane.py  Fig. 2: the plane and paths, the triangle's mixture, the census of P1 / P2, sections and extrema counts, curves
  lorenz_x.py       Fig. 3: the x-only conventions, the target's events and exponents
  single.py, line.py, routes.py   Fig. 3: single models, the line and its events, the route classes
  reservoir.py      Erdos-Renyi / symmetric reservoirs and analytic input layers (earlier checks)
  io.py             configurations, output directories, provenance (config snapshot, git commit, versions)
outputs/<group>/<run>/metrics/   committed: config_snapshot.json and the tables
outputs/<group>/<run>/raw/       not tracked: reservoirs, readouts, orbits
tests/test_basic.py             fast checks (python -m pytest tests)
```

Every `metrics/` directory holds `config_snapshot.json` (the configuration, the git commit it ran at, the library versions and the derived conventions). Tables of a `pair` run: `points.csv` (one row per grid point: the rank-1 label, how many starts, how many diverged / saturated, how many attractors), `attractors.csv` (one row per attractor: rank, label, exponents, period, how many orbits landed on it and from where), `transients.csv` (transient chaos: lifetimes and where the orbits went), `maxima.csv`, `fixed_points.csv`, `root_locus.csv`, `truth.csv`, `spectrum.csv`, `single_models.csv/json`, `events.json`. Of a `seeds` run: `routes.csv/json`, `summary.json`. Of a `models` run: `models.csv/json`. Of a `pairs` run: `pairs.csv` (one row per pair: its category, the Hopf points of C+ and C- nearest 24.74, the end of chaos, the transient chaos, the class and the route), `pairs.json` (the events of every pair in full), `pair_points.csv` (one row per pair and grid point: the labels, lambda_1 of the rank-1 attractor, the modulus of the complex pair of C+ and of C- and their stability, from which the events are recomputed), `summary.json` (per category: the pairs of each class, the Hopf points, the end of chaos); every grid point in full (attractors, fixed points, transients) in `raw/pairs_detail.json`, not tracked (39 MB). Of a `rossler_plane` run: `plane.csv` (one row per point: label, exponents, counts, the census of P1 and P2, for the mixture the weights and the moving eigenvalues; `maxima.csv` on a path; for the mixture `spectrum.csv`, the reservoir's eigenvalues flagged where the closed loop moves them). Of a `rossler_sections` run: `sections.csv` (extrema counts and kind). Of a `lorenz_full` run: `points.csv` (with `fixed_point_class`, the name of the rank-1 fixed point, and `reach`), `fixed_points.csv` (with the leading multiplier `mu1_re`, `mu1_im`), `maxima.csv`, `root_locus.csv`, `separatrix.csv`, `events.json` (with `origin_stable`, the runs of grid points where the origin is stable, `origin_losses`, every loss of its stability and how -- for a pitchfork, where the pair was judged, its size and its asymmetry --, `pitchfork` and `pitchfork_asymmetry`, and `fixed_point_class` at every grid point whose rank-1 attractor is a fixed point); for the line and the gain also `spectrum.csv` (the reservoir's eigenvalues, flagged where the closed loop moves them; for the random control, the closed loop's eigenvalues at each sample's model, flagged outside the disc of A_0, and `root_locus.csv` the eigenvalues outside that disc at every point) and `records.csv` (the records the models are trained on, the warm-up rows flagged). Of a `lorenz_full_observe_seed/seeds` run: `seeds.csv` (one row per seed and sweep: the events, with where the origin is stable, how it loses stability, the pitchfork and its pair's asymmetry), `seeds.json` (the same with the label of every grid point), `summary.json` (each event over the seeds).
