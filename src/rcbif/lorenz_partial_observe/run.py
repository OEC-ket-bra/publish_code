"""Fig. 3 -- the Lorenz system observed through x alone (configs/lorenz_partial_observe/): the kinds

* ``lorenz_partial``       -- one sweep along rho, ``method`` line (the models of two training points mixed along rho,
  :func:`rcbif.lorenz_route.pred_point.measure_line` with x alone observed), every grid point read by
  :func:`rcbif.multistart.measure_point` the same way for every model, as in Fig. 1; also whether its two training-point
  models reproduce their training points, and the class of its route (the target is Fig. 1's: lorenz_full_observe/truth);
* ``lorenz_partial_seeds`` -- the line over reservoir seeds (A_0 and the direction of W_in change, nothing else), each seed run
  by the same code and laid out as a run in outputs/<group>/<run>/s<kk>/line/ (not committed), and their events, verdicts and
  classes.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rcbif.configuration_reservoir import build_reservoir
from rcbif.io import OutputDir, make_grid
from rcbif.lorenz_partial_observe import routes, tables, train_point
from rcbif.lorenz_partial_observe.setup import N_OBSERVED, Setup
from rcbif.lorenz_route import events
from rcbif.lorenz_route import tables as route_tables
from rcbif.lorenz_route.events import GRID_TOL
from rcbif.lorenz_route.point import abs_x_maxima, point_row
from rcbif.lorenz_route.pred_point import measure_line
from rcbif.lorenz_route.run import model_box, print_events, seed_config

# the Hopf point of C+ / C- a seed study reports of every seed: the crossing nearest the target's (the training points lie
# above it)
HOPF_KEYS = ("hopf_C+_nearest", "hopf_C-_nearest")

# the setup, the reservoir, the training-point models and the box of the current sweep, in each worker of its pool
_STATE = {}


def _init_process(cfg, models, box):
    """In each worker of a sweep's pool: the setup, the reservoir, the training points and their two models
    (:class:`rcbif.lorenz_route.train_point.TrainedModel`) and the box -- the models and the box made once, by the caller,
    and handed over as they are."""
    _STATE.clear()
    _STATE["setup"] = Setup.from_config(cfg)
    _STATE["res"] = build_reservoir(cfg["rc"]["reservoir"], n_inputs=N_OBSERVED)
    _STATE["train_points"] = [float(v) for v in cfg["train_points"]]
    _STATE["models"] = models
    _STATE["box"] = box


def _measure_grid_point(x):
    """One grid point of the line: the row of points.csv (with the fixed points, the root locus and the separatrix rows), the
    maxima of |x| on the rank-1 attractor (:func:`rcbif.lorenz_route.point.abs_x_maxima`) and its tail."""
    setup = _STATE["setup"]
    t0 = time.time()
    rho_a, rho_b = _STATE["train_points"]
    out, moving_eigs = measure_line(
        setup,
        _STATE["res"],
        _STATE["models"][rho_a],
        _STATE["models"][rho_b],
        rho_a,
        rho_b,
        x,
        _STATE["box"],
        N_OBSERVED,
    )
    row, _, tail = point_row(out, x, moving_eigs, t0)
    return row, abs_x_maxima(tail), (None if tail is None else np.asarray(tail, np.float32))


def run_lorenz_partial(cfg, out: OutputDir, workers, smoke):
    """Lorenz observed through x along rho: ``method`` line (the two training-point models mixed along rho); every point read
    by :func:`rcbif.multistart.measure_point` the same way for every model. Writes points.csv, fixed_points.csv, maxima.csv
    (|x| maxima of the rank-1 attractor), root_locus.csv, events.json, separatrix.csv, spectrum.csv
    (:meth:`rcbif.configuration_reservoir.Reservoir.spectrum_rows`), records.csv (the target's records at the two training
    points, :func:`rcbif.lorenz_partial_observe.tables.write_records`) and train_point_models.csv / .json (the two models:
    their checks and whether each reproduces its training point), and in events.json the class of the route; raw/tails.npz
    (the rank-1 attractor's orbit at every grid point)."""
    rho_a, rho_b = (float(v) for v in cfg["train_points"])
    xs = make_grid(**cfg["grid"])
    if smoke:  # a few grid points around the training points, and a short horizon for the target's exponents there
        xs = make_grid(rho_a - 2.0, rho_b + 1.0, 1.0)
        cfg = dict(cfg, rc=dict(cfg["rc"], records=dict(cfg["rc"]["records"], truth_tu=100.0)))
    if cfg["method"] != "line":
        raise ValueError(f"unknown method {cfg['method']!r}; Fig. 3 sweeps the line (its target is Fig. 1's)")
    setup = Setup.from_config(cfg)
    box = model_box(cfg, N_OBSERVED, setup.th.box_margin)
    extra = {
        "transient_steps": setup.transient_steps,
        "n_points": len(xs),
        "workers": workers,
        "smoke": smoke,
    }
    models, model_rows = {}, []
    for rho in (rho_a, rho_b):  # a training-point model is judged by the sweep's reading at its rho
        if not np.any(np.abs(xs - rho) < GRID_TOL):
            raise ValueError(f"the training point rho = {rho:g} is not a point of the grid")
    res = build_reservoir(cfg["rc"]["reservoir"], n_inputs=N_OBSERVED)
    for rho in (rho_a, rho_b):
        t0 = time.time()
        row, model = train_point.train(setup, res, rho)
        row["seconds"] = round(time.time() - t0, 1)
        models[rho] = model
        model_rows.append(row)
    checks = {f"{r['rho']:g}": {"fit": r["fit"], "reach": r["reach"], "readout": r["readout"]} for r in model_rows}
    extra.update(reservoir=res.hp, checks=checks, box=box.as_dict())
    out.snapshot(cfg, extra)
    print(
        f"Lorenz, x observed, {cfg['method']}: {len(xs)} points ({xs[0]:g}..{xs[-1]:g})"
        + f", training points {cfg['train_points']}, fits { {k: v['fit'] for k, v in checks.items()} }",
        flush=True,
    )
    t0 = time.time()
    rows, secs, tails = [], {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_process, initargs=(cfg, models, box)) as ex:
        for k, (row, sec, tail) in enumerate(ex.map(_measure_grid_point, [float(x) for x in xs], chunksize=1)):
            rows.append(row)
            secs[f"sec_{k:05d}"] = sec
            if tail is not None:
                tails[f"tail_{k:05d}"] = tail
    ev = events.full_events(rows, setup.pitchfork_radius, setup.th.saturation)
    for r in model_rows:
        k = int(np.argmin(np.abs(xs - r["rho"])))
        train_point.judge(r, rows[k], tails.get(f"tail_{k:05d}"), setup.reproduction)
    cls, description, flags = routes.route_class(rows, rho_a, rho_b, setup.rho_chaos_end, setup.chaos_end_tol)
    route = {
        "class": cls,
        "description": description,
        "flags": flags,
        "route": routes.route_string(routes.segments(rows)),
    }
    ev.update(route_class=cls, route_description=description, route_flags=flags, route=route["route"])
    ev["seconds"] = round(time.time() - t0, 1)
    route_tables.write_sweep_tables(out, rows, secs)
    out.write_json("events.json", ev)
    np.savez_compressed(out.raw / "tails.npz", x=xs, **tails)
    # the reservoir's spectrum and the two training-point models
    out.write_csv("spectrum.csv", res.spectrum_rows([models[rho_a].w_out, models[rho_b].w_out]))
    out.write_json("train_point_models.json", {"rows": model_rows})
    out.write_csv("train_point_models.csv", [{**tables.model_row(r), "seconds": r["seconds"]} for r in model_rows])
    tables.write_records(out, setup, (rho_a, rho_b))
    for r in model_rows:
        print(
            f"  training-point model at rho {r['rho']:g}: {'reproduces' if r['success'] else 'FAILS'}, label {r['label']}, "
            f"readout rank {r['readout']['rank']}, fit {r['fit']:.2e},"
            f" VPT from the training start {r['vpt_from_start_LT']:.1f} LT",
            flush=True,
        )
    print_events(rows, ev, f"; route {ev['route_class']}: {ev['route_description']}")
    return ev, checks, model_rows, route


def run_lorenz_partial_seeds(cfg, out: OutputDir, workers, smoke):
    """Fig. 3 over reservoir seeds: A_0 changes, and with it the direction of W_in; nothing else. For every seed, each of the
    ``methods`` (the line, on Fig. 3's grid) run by the same code as Fig. 3 (run_lorenz_partial) with the run's configs
    (:func:`rcbif.lorenz_route.run.seed_config`), each laid out as a Fig. 3 run in outputs/<group>/<run>/s<kk>/<method>/ (not
    committed). Writes seeds.csv (the events, the verdicts of the two training-point models and the route of every seed),
    seeds.json (the same with the label of every grid point), train_point_models.csv (the two models of every seed) and
    summary.json (each event over the seeds, the seeds of each class and the share of class A)."""
    seeds = list(range(cfg["seeds"][0], cfg["seeds"][1] + 1))
    if smoke:
        seeds = seeds[:2]
    out.snapshot(cfg, {"seeds": seeds, "workers": workers, "smoke": smoke})
    print(
        f"Fig. 3 over {len(seeds)} seeds: "
        + ", ".join(f"{m} {spec['grid']}" for m, spec in cfg["methods"].items())
        + f", {workers} workers",
        flush=True,
    )
    t0 = time.time()
    rho_hopf = Setup.from_config(cfg).rho_hopf
    seed_rows = []
    for seed in seeds:
        for method in cfg["methods"]:
            c = seed_config(cfg, "lorenz_partial", out.name, seed, method)
            ev, checks, models, route = run_lorenz_partial(c, OutputDir(c["experiment"]), workers, smoke)
            seed_rows.append(
                {
                    "seed": int(seed),
                    "method": method,
                    "fits": checks,
                    "events": ev,
                    HOPF_KEYS[0]: route_tables.nearest(ev["hopf_C+"], rho_hopf),
                    HOPF_KEYS[1]: route_tables.nearest(ev["hopf_C-"], rho_hopf),
                    "models": [{k: r[k] for k in tables.MODEL_KEYS} for r in models],
                    "route": route,
                }
            )
            print(
                f"== seed {seed:2d} {method}: training points {'/'.join('OK' if r['success'] else 'bad' for r in models)},"
                f" homoclinic + {ev['homoclinic_+'][:1]} - {ev['homoclinic_-'][:1]},"
                f" Hopf C+ {ev['hopf_C+']} C- {ev['hopf_C-']}, chaos from {ev['chaos_from']}, leaves from {ev['leaves_from']},"
                f" route {route['class']}: {route['route']}",
                flush=True,
            )
    out.write_json("seeds.json", {"seeds": seeds, "rows": seed_rows})
    out.write_csv(
        "seeds.csv",
        [{**route_tables.seed_row(r, HOPF_KEYS), **tables.route_columns(r["models"], r["route"])} for r in seed_rows],
    )
    out.write_csv(
        "train_point_models.csv",
        [
            {"seed": r["seed"], "model": "AB"[k], **tables.model_row(q)}
            for r in seed_rows
            for k, q in enumerate(r["models"])
        ],
    )
    summary = {"seeds": seeds, "seconds": round(time.time() - t0, 1)}
    for method in cfg["methods"]:
        method_rows = [r for r in seed_rows if r["method"] == method]
        summary[method] = {**route_tables.method_summary(method_rows, HOPF_KEYS), **tables.class_summary(method_rows)}
        print(
            f"== {method}: classes "
            + "; ".join(f"{k}: {len(v)}" for k, v in summary[method]["classes"].items())
            + f"; A {len(summary[method]['class_A'])}/{len(method_rows)} of all seeds,"
            f" both training-point models pass {summary[method]['n_both_train_point_models_pass']}/{len(method_rows)},"
            f" of which A {len(summary[method]['class_A_given_train_point_pass'])}",
            flush=True,
        )
    out.write_json("summary.json", summary)
    print(f"done in {summary['seconds']} s", flush=True)


KINDS = {"lorenz_partial": run_lorenz_partial, "lorenz_partial_seeds": run_lorenz_partial_seeds}
