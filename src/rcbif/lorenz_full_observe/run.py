"""Fig. 1 -- the Lorenz system fully observed (configs/lorenz_full_observe/): the kinds

* ``lorenz_full``       -- one sweep, ``method`` line (the models of two training points mixed along rho), gain (the first
  training point's model at feedback gain eps), truth (the target along rho) or reference (the reference of the gain along
  eps: the Lorenz system at the training point plus kappa E, kappa = ln(eps) / dt), every grid point read by
  :func:`rcbif.multistart.measure_point` the same way for every model;
* ``lorenz_full_seeds`` -- the line and the gain over reservoir seeds (A_0 changes, and with it the eigenvectors that make
  W_in; nothing else), each seed laid out as a Fig. 1 run in outputs/<group>/<run>/s<kk>/<method>/ (not committed), and their
  events;
* ``lorenz_full_branches`` -- the line at a few rho with the two branches of the origin's unstable manifold kept whole (the
  separatrix method drawn).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rcbif.classify import reach_of
from rcbif.configuration_reservoir import build_reservoir
from rcbif.io import OutputDir, make_grid
from rcbif.lorenz_full_observe import pred_point, tables, train_point
from rcbif.lorenz_full_observe.setup import N_OBSERVED, Setup
from rcbif.lorenz_route import events
from rcbif.lorenz_route import tables as route_tables
from rcbif.lorenz_route.point import abs_x_maxima, point_row
from rcbif.lorenz_route.pred_point import measure_line
from rcbif.lorenz_route.run import model_box, print_events, seed_config

# the Hopf point of C+ / C- a seed study reports of every seed: the first crossing above the training points
HOPF_KEYS = ("hopf_C+_above", "hopf_C-_above")

# the experiment it was made for, the configuration, its setup and, for a model, the reservoir, the training-point models and
# the box, in this process (the main one and each worker of a sweep's pool)
_STATE = {}


def _init_process(cfg):
    """Make what a sweep of ``cfg`` needs in this process: the setup and, for a model (method line or gain), the reservoir, the
    models of the training points (:class:`rcbif.lorenz_route.train_point.TrainedModel`) and the box
    (:func:`rcbif.lorenz_route.run.model_box`); the target's run (method truth) and the gain's reference (method reference)
    hold none. Made once per process and experiment: a worker started by fork (Linux) inherits what the main process made for
    the same experiment and keeps it; a worker started by spawn (Windows, macOS) makes its own."""
    if _STATE.get("key") == cfg["experiment"]:
        return
    _STATE.clear()
    _STATE["key"] = cfg["experiment"]
    _STATE["cfg"] = cfg
    _STATE["setup"] = setup = Setup.from_config(cfg)
    if cfg["method"] in ("line", "gain"):
        res = build_reservoir(cfg["rc"]["reservoir"], n_inputs=N_OBSERVED)
        _STATE["res"] = res
        _STATE["models"] = {float(rho): train_point.train(setup, res, float(rho)) for rho in cfg["train_points"]}
        _STATE["box"] = model_box(cfg, N_OBSERVED, setup.th.box_margin)
    elif cfg["method"] in ("truth", "reference"):  # read as the target is: no reservoir, no model, no box
        pass
    else:
        raise ValueError(f"unknown method {cfg['method']!r}")


def _model_checks():
    """The fit of every training point's model, the reach of the samples it was fitted to and the readout's solve, by training
    point."""
    return {
        f"{rho:g}": {"fit": m.fit, "reach": reach_of(m.training_series), "readout": m.readout}
        for rho, m in _STATE["models"].items()
    }


def _measure_grid_point(x):
    """One grid point: the row of points.csv (with the fixed points, the root locus and the separatrix rows), the maxima of
    the section coordinate (classifier.json's ``section``) on the rank-1 attractor, and its tail."""
    cfg, setup = _STATE["cfg"], _STATE["setup"]
    t0 = time.time()
    if cfg["method"] == "truth":
        out = pred_point.measure_truth(setup, x)
        moving_eigs = []  # the target has no reservoir: no root locus
    elif cfg["method"] == "reference":  # x is eps; the system is the training point's
        out = pred_point.measure_reference(setup, float(cfg["train_points"][0]), x)
        moving_eigs = []
    elif cfg["method"] == "gain":
        rho_train = float(cfg["train_points"][0])
        out, moving_eigs = pred_point.measure_gain(
            setup, _STATE["res"], _STATE["models"][rho_train], rho_train, x, _STATE["box"]
        )
    elif cfg["method"] == "line":
        rho_a, rho_b = (float(v) for v in cfg["train_points"])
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
    else:
        raise ValueError(f"unknown method {cfg['method']!r}")
    row, section_maxima, tail = point_row(out, x, moving_eigs, t0)
    return row, np.asarray(section_maxima, np.float32), (None if tail is None else np.asarray(tail, np.float32))


def run_lorenz_full(cfg, out: OutputDir, workers, smoke):
    """Lorenz fully observed along one axis: ``method`` line (the two training points' models mixed along rho), gain (the first
    training point's model at feedback gain eps), truth (the target along rho) or reference (the gain's reference along eps);
    every point read by :func:`rcbif.multistart.measure_point` the same way for every model. Writes points.csv,
    fixed_points.csv, maxima.csv (the maxima of the section coordinate on the rank-1 attractor), root_locus.csv, events.json,
    separatrix.csv; for the target maxima_x.csv (the maxima of |x|: Fig. 3 lays this target under its line); for the line and
    the gain spectrum.csv (:meth:`rcbif.configuration_reservoir.Reservoir.spectrum_rows`; for the random input layer
    root_locus.csv holds, at every point, the eigenvalues outside the disc of A_0, and events.json their fewest and most) and
    records.csv (the records of the training points, the warm-up rows flagged); raw/tails.npz (the rank-1 attractor's orbit at
    every grid point)."""
    xs = make_grid(**cfg["grid"])
    if smoke:
        xs = xs[:: max(1, len(xs) // 10)][:10]
    _init_process(cfg)
    setup = _STATE["setup"]
    if cfg["method"] in ("line", "gain"):  # a model: its reservoir, checks, box, spectrum and records
        read_as_target = False
    elif cfg["method"] in ("truth", "reference"):  # read as the target is
        read_as_target = True
    else:
        raise ValueError(f"unknown method {cfg['method']!r}")
    extra = {
        "transient_steps": setup.transient_steps,
        "n_points": len(xs),
        "workers": workers,
        "smoke": smoke,
    }
    if read_as_target:
        res, checks = None, {}
    else:
        res = _STATE["res"]
        checks = _model_checks()
        extra.update(reservoir=res.hp, checks=checks, box=_STATE["box"].as_dict())
    out.snapshot(cfg, extra)
    print(
        f"Lorenz, full observation, {cfg['method']}: {len(xs)} points ({xs[0]:g}..{xs[-1]:g})"
        + (
            ""
            if read_as_target
            else f", training points {cfg['train_points']}, input scale {cfg['rc']['reservoir']['input_scale']}, fits {checks}"
        ),
        flush=True,
    )
    t0 = time.time()
    rows, secs, tails = [], {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_process, initargs=(cfg,)) as ex:
        for k, (row, sec, tail) in enumerate(ex.map(_measure_grid_point, [float(x) for x in xs], chunksize=1)):
            rows.append(row)
            secs[f"sec_{k:05d}"] = sec
            if tail is not None:
                tails[f"tail_{k:05d}"] = tail
    ev = events.full_events(rows, setup.pitchfork_radius, setup.th.saturation)
    ev["seconds"] = round(time.time() - t0, 1)
    # with the random input layer: how many eigenvalues training puts outside the disc of A_0
    if res is not None and res.hp["input_layer"] == "random":
        n_moved = [len(r["moving_eigs"]) for r in rows]
        ev["moved_count"] = [min(n_moved), max(n_moved)]
    route_tables.write_sweep_tables(out, rows, secs)
    # the target is laid under Fig. 3's line too, whose diagram is drawn over the maxima of |x|
    if cfg["method"] == "truth":
        absx = {f"sec_{k:05d}": abs_x_maxima(tails.get(f"tail_{k:05d}")) for k in range(len(rows))}
        route_tables.write_maxima(out, "maxima_x.csv", rows, absx)
    out.write_json("events.json", ev)
    np.savez_compressed(out.raw / "tails.npz", x=xs, **tails)
    if not read_as_target:  # the reservoir's spectrum and the records the models were trained on
        out.write_csv(
            "spectrum.csv", res.spectrum_rows([_STATE["models"][float(rho)].w_out for rho in cfg["train_points"]])
        )
        tables.write_records(out, setup, cfg["train_points"])
    print_events(rows, ev)
    return ev, checks


def run_lorenz_full_seeds(cfg, out: OutputDir, workers, smoke):
    """Fig. 1 over reservoir seeds: A_0 changes, and with it the eigenvectors that make W_in; nothing else. For every seed, each
    of the ``methods`` (the line and the gain, on Fig. 1's grids) run by the same code as Fig. 1 (run_lorenz_full) with the
    run's configs (:func:`rcbif.lorenz_route.run.seed_config`), each laid out as a Fig. 1 run in
    outputs/<group>/<run>/s<kk>/<method>/ (not committed; the seed's figure: scripts/plot_lorenz_route.py --line
    <group>/<run>/s<kk>/line --gain <group>/<run>/s<kk>/gain). Writes seeds.csv (the events of every seed and method; of the
    homoclinic explosion, the lowest interval of each branch), seeds.json (the same with the label of every grid point and the
    readouts' solves) and summary.json (each event over the seeds)."""
    seeds = list(range(cfg["seeds"][0], cfg["seeds"][1] + 1))
    if smoke:
        seeds = seeds[:2]
    out.snapshot(cfg, {"seeds": seeds, "workers": workers, "smoke": smoke})
    print(
        f"Fig. 1 over {len(seeds)} seeds: "
        + ", ".join(f"{m} {spec['grid']}" for m, spec in cfg["methods"].items())
        + f", {workers} workers",
        flush=True,
    )
    t0 = time.time()
    seed_rows = []
    for seed in seeds:
        for method, spec in cfg["methods"].items():
            c = seed_config(cfg, "lorenz_full", out.name, seed, method)
            ev, checks = run_lorenz_full(c, OutputDir(c["experiment"]), workers, smoke)
            if spec["method"] == "gain":  # where the training points sit: eps = 1 on the gain axis
                top = 1.0
            elif spec["method"] == "line":
                top = max(float(v) for v in spec["train_points"])
            else:
                raise ValueError(f"unknown method {spec['method']!r}")
            seed_rows.append(
                {
                    "seed": int(seed),
                    "method": method,
                    "fits": checks,
                    "events": ev,
                    HOPF_KEYS[0]: route_tables.first_above(ev["hopf_C+"], top),
                    HOPF_KEYS[1]: route_tables.first_above(ev["hopf_C-"], top),
                }
            )
            print(
                f"== seed {seed:2d} {method}: origin stable {ev['origin_stable']},"
                f" loses stability {[(d['between'], d['kind']) for d in ev['origin_losses']]},"
                f" homoclinic + {ev['homoclinic_+'][:1]} - {ev['homoclinic_-'][:1]},"
                f" Hopf C+ {ev['hopf_C+']} C- {ev['hopf_C-']},"
                f" chaos from {ev['chaos_from']}, leaves from {ev['leaves_from']}",
                flush=True,
            )
    out.write_json("seeds.json", {"seeds": seeds, "rows": seed_rows})
    out.write_csv("seeds.csv", [route_tables.seed_row(r, HOPF_KEYS) for r in seed_rows])
    summary = {"seeds": seeds, "seconds": round(time.time() - t0, 1)}
    for method in cfg["methods"]:
        method_rows = [r for r in seed_rows if r["method"] == method]
        summary[method] = route_tables.method_summary(method_rows, HOPF_KEYS)
        print(
            f"== {method}: origin never stable {summary[method]['origin_never_stable']}/{len(method_rows)}; "
            + "; ".join(
                f"{k} {d['found']}/{d['of']} median {d['median']} [{d['min']}, {d['max']}]"
                for k, d in summary[method].items()
                if isinstance(d, dict) and "found" in d
            ),
            flush=True,
        )
    out.write_json("summary.json", summary)
    print(f"done in {summary['seconds']} s", flush=True)


def run_lorenz_full_branches(cfg, out: OutputDir, workers, smoke):
    """The separatrix method drawn: the line at a few rho (``points``), each read as a ``lorenz_full`` line reads it, with the
    two branches of the origin's unstable manifold kept whole (the classifier's ``separatrix`` entry with ``keep_orbits``;
    nothing else changes, so the tables are the line's rows at these rho). Writes points.csv, fixed_points.csv, maxima.csv,
    root_locus.csv and separatrix.csv of these points, and raw/branches.npz: the rho of the points (``x``) and every branch in
    the readout, up to where it diverges (``branch_<k>_plus``, ``branch_<k>_minus`` at the k-th point)."""
    if cfg["method"] != "line":
        raise ValueError(f"the branches are drawn on the line, not on method {cfg['method']!r}")
    xs = np.round(np.asarray(cfg["points"], float), 6)
    if smoke:
        xs = xs[:1]
    cfg = dict(
        cfg,
        classifier=dict(cfg["classifier"], separatrix=dict(cfg["classifier"]["separatrix"], keep_orbits=True)),
    )
    _init_process(cfg)
    out.snapshot(
        cfg,
        {
            "n_points": len(xs),
            "workers": workers,
            "smoke": smoke,
            "reservoir": _STATE["res"].hp,
            "checks": _model_checks(),
            "box": _STATE["box"].as_dict(),
        },
    )
    print(f"Lorenz, full observation, the branches of the line at rho {[float(x) for x in xs]}", flush=True)
    t0 = time.time()
    rows, secs, orbits = [], {}, {}
    with ProcessPoolExecutor(max_workers=min(workers, len(xs)), initializer=_init_process, initargs=(cfg,)) as ex:
        for k, (row, sec, _) in enumerate(ex.map(_measure_grid_point, [float(x) for x in xs], chunksize=1)):
            for b in row["separatrix"]:
                if "orbit" in b:
                    orbits[f"branch_{k}_{tables.BRANCH_NAMES[b['branch']]}"] = np.asarray(b.pop("orbit"), np.float32)
            rows.append(row)
            secs[f"sec_{k:05d}"] = sec
            print(
                f"rho {row['x']:g}: " + ", ".join(f"{b['branch']} {b.get('sides')}" for b in row["separatrix"]),
                flush=True,
            )
    route_tables.write_sweep_tables(out, rows, secs)
    np.savez_compressed(out.raw / "branches.npz", x=xs, **orbits)
    print(f"done in {round(time.time() - t0, 1)} s", flush=True)


KINDS = {
    "lorenz_full": run_lorenz_full,
    "lorenz_full_seeds": run_lorenz_full_seeds,
    "lorenz_full_branches": run_lorenz_full_branches,
}
