"""Fig. 1 -- the Lorenz system fully observed (configs/lorenz_full_observe/): the kinds

* ``lorenz_full``       -- one sweep, ``method`` line (the models of two training points mixed along rho), gain (the first training point's model at
  feedback gain eps), truth (the target along rho) or reference (the reference of the gain along eps: the Lorenz system at the
  training point plus kappa E, kappa = ln(eps) / dt), every grid point read by the one procedure;
* ``lorenz_full_seeds`` -- the line and the gain over reservoir seeds (A_0 changes, and with it the eigenvectors that make W_in;
  nothing else), each seed laid out as a Fig. 1 run in outputs/<group>/<run>/s<kk>/<method>/ (not committed), and their events;
* ``lorenz_full_branches`` -- the line at a few rho with the two branches of the origin's unstable manifold kept whole (the
  separatrix method drawn).
"""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rcbif.closed_loop import CloopEps
from rcbif.configuration_reservoir import build_reservoir
from rcbif.io import OUTPUTS, OutputDir, make_grid
from rcbif.lorenz_full_observe import pred_point, tables, train_point
from rcbif.lorenz_full_observe.setup import Setup
from rcbif.lorenz_route import events
from rcbif.lorenz_route import tables as route_tables
from rcbif.lorenz_route.point import abs_x_maxima, point_row
from rcbif.run_reservoir import even_rows, reach_of
from rcbif.target_box import box_of_table

# the Hopf point of C+ / C- a seed study reports of every seed: the first crossing above the training points
HOPF_KEYS = ("hopf_C+_above", "hopf_C-_above")

_F = {}  # the reservoir, the training points' models and the box of the current configuration, in each process


def model_box(cfg, setup):
    """The box a model of ``cfg`` is held to (:mod:`rcbif.target_box`): the target's extent over a range of rho, read from the
    target's run (``box_from``: its points.csv) -- for the line, the range of its grid; for the gain, whose variable the target
    does not have, the line's (``box_rho``)."""
    if cfg["method"] == "line":
        lo, hi = float(cfg["grid"]["lo"]), float(cfg["grid"]["hi"])
    elif cfg["method"] == "gain":
        lo, hi = float(cfg["box_rho"]["lo"]), float(cfg["box_rho"]["hi"])
    else:
        raise ValueError(f"no box for method {cfg['method']!r}")
    return box_of_table(
        OUTPUTS / cfg["box_from"] / "metrics" / "points.csv",
        lambda r: lo - 1e-9 <= float(r["x"]) <= hi + 1e-9,
        3,
        setup.th.box_margin,
    )


def _init_full(cfg):
    """The reservoir, the models of the training points (W_out, fit, training states, the samples they predict, solve info) and the
    box (:func:`model_box`) for ``cfg``; the target's run (method truth) and the gain's reference (method reference) hold none."""
    if _F.get("key") == cfg["experiment"]:
        return
    _F.clear()
    _F["key"] = cfg["experiment"]
    _F["setup"] = setup = Setup.from_config(cfg)
    if cfg["method"] in ("truth", "reference"):
        return
    res = build_reservoir(cfg["rc"]["reservoir"], n_inputs=3)
    _F["res"] = res
    _F["models"] = {float(rho): train_point.train(setup, res, float(rho)) for rho in cfg["train_points"]}
    _F["box"] = model_box(cfg, setup)


def _fits():
    """The fit of every training point's model, the reach of its samples and the readout's solve, by training point."""
    return {f"{rho:g}": {"fit": m[1], "reach": reach_of(m[3]), "readout": m[4]} for rho, m in _F["models"].items()}


def _job_full(spec):
    """One grid point: the row of points.csv (with the fixed points, the moving eigenvalues and the separatrix rows), the z maxima
    of the rank-1 attractor and its tail."""
    cfg, x = spec
    _init_full(cfg)
    setup = _F["setup"]
    t0 = time.time()
    if cfg["method"] not in ("truth", "reference", "gain", "line"):
        raise ValueError(f"unknown method {cfg['method']!r}")
    if cfg["method"] == "truth":
        out = pred_point.measure_truth(setup, x)
        me = []
    elif cfg["method"] == "reference":  # x is eps; the system is the training point's
        out = pred_point.measure_reference(setup, float(cfg["train_points"][0]), x)
        me = []
    elif cfg["method"] == "gain":
        res = _F["res"]
        W, _, S, T, _ = _F["models"][float(cfg["train_points"][0])]
        loop = CloopEps(
            w_res=res.A,
            w_in=res.W_in,
            bias=res.b,
            w_out=W,
            dt=setup.dt,
            training_states=S,
            training_series=T,
            eps=float(x),
        )
        out = pred_point.measure_gain(setup, res, loop, float(cfg["train_points"][0]), _F["box"])
        me = res.moving_eigs(x * W)
    elif cfg["method"] == "line":
        res = _F["res"]
        rA, rB = (float(v) for v in cfg["train_points"])
        WA, _, SA, TA, _ = _F["models"][rA]
        WB, _, SB, TB, _ = _F["models"][rB]
        T = np.vstack([TA, TB])
        S = np.vstack([SA, SB])
        out = pred_point.measure_line(
            setup,
            res,
            WA,
            WB,
            rA,
            rB,
            x,
            even_rows(S, setup.n_starts),
            max(reach_of(TA), reach_of(TB)),
            T,
            _F["box"],
        )
        s_ = (x - rA) / (rB - rA)
        me = res.moving_eigs((1.0 - s_) * WA + s_ * WB)
    row, sec, tail = point_row(out, x)
    row["moving_eigs"] = [complex(v) for v in me]
    row["seconds"] = round(time.time() - t0, 1)
    row["separatrix"] = [dict(r, x=float(x)) for r in out.get("separatrix", [])]
    return row, np.asarray(sec, np.float32), (None if tail is None else np.asarray(tail, np.float32))


def run_lorenz_full(cfg, out: OutputDir, workers, smoke):
    """Lorenz fully observed along one axis: ``method`` line (the two training points' models mixed along rho), gain (the first training point's
    model at feedback gain eps), truth (the target along rho) or reference (the gain's reference along eps); every point read by
    the one procedure. Writes points.csv,
    fixed_points.csv, maxima.csv (z maxima of the rank-1 attractor), root_locus.csv, events.json, separatrix.csv; for the target
    maxima_x.csv (the maxima of |x|: Fig. 3 lays this target under its line); for the line and the gain spectrum.csv
    (:meth:`rcbif.configuration_reservoir.Reservoir.spectrum_rows`; for the random input layer root_locus.csv holds, at every
    point, the eigenvalues outside the disc of A_0, and events.json their fewest and most) and records.csv (the records of the
    training points, the warm-up rows flagged); raw/tails.npz (the rank-1 attractor's orbit at every grid point)."""
    xs = make_grid(**cfg["grid"])
    if smoke:
        xs = xs[:: max(1, len(xs) // 10)][:10]
    _init_full(cfg)
    setup = _F["setup"]
    if cfg["method"] in ("line", "gain"):  # a model: its reservoir, checks, box, spectrum and records
        truth = False
    elif cfg["method"] in ("truth", "reference"):  # read as the target is
        truth = True
    else:
        raise ValueError(f"unknown method {cfg['method']!r}")
    extra = {
        "transient_steps": setup.transient_steps,
        "n_points": len(xs),
        "workers": workers,
        "smoke": smoke,
    }
    checks = {}
    if not truth:
        res = _F["res"]
        checks = _fits()
        extra.update(reservoir=res.hp, checks=checks, box=_F["box"].as_dict())
    out.snapshot(cfg, extra)
    print(
        f"Lorenz, full observation, {cfg['method']}: {len(xs)} points ({xs[0]:g}..{xs[-1]:g})"
        + (
            ""
            if truth
            else f", training points {cfg['train_points']}, input scale {cfg['rc']['reservoir']['input_scale']}, fits {checks}"
        ),
        flush=True,
    )
    t0 = time.time()
    rows, secs, tails = [], {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_full, initargs=(cfg,)) as ex:
        for k, (row, sec, tail) in enumerate(ex.map(_job_full, [(cfg, float(x)) for x in xs], chunksize=1)):
            rows.append(row)
            secs[f"sec_{k:05d}"] = sec
            if tail is not None:
                tails[f"tail_{k:05d}"] = tail
    ev = events.full_events(rows, setup.pitchfork_radius, setup.th.saturation)
    ev["seconds"] = round(time.time() - t0, 1)
    random_layer = not truth and res.hp["input_layer"] == "random"
    if random_layer:  # how many eigenvalues training puts outside the disc of A_0
        n_moved = [len(r["moving_eigs"]) for r in rows]
        ev["moved_count"] = [min(n_moved), max(n_moved)]
    route_tables.write_sweep_tables(out, rows, secs)
    # the target is laid under Fig. 3's line too, whose diagram is drawn over the maxima of |x|
    if cfg["method"] == "truth":
        absx = {f"sec_{k:05d}": abs_x_maxima(tails.get(f"tail_{k:05d}")) for k in range(len(rows))}
        route_tables.write_maxima(out, "maxima_x.csv", rows, absx)
    out.write_json("events.json", ev)
    np.savez_compressed(out.raw / "tails.npz", x=xs, **tails)
    if not truth:  # the reservoir's spectrum and the records the models were trained on
        out.write_csv("spectrum.csv", res.spectrum_rows([_F["models"][float(rho)][0] for rho in cfg["train_points"]]))
        tables.write_records(out, setup, cfg["train_points"])
    print("labels: " + ", ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in rows).most_common()), flush=True)
    losses = [
        f"{d['between']} {d['kind']} ({d['multiplier']}, continued {d['continued']}, near: "
        + ", ".join(
            f"{q['class']} {'stable' if q['stable'] else 'unstable'} side {q['side']} at {q['distance']}"
            for q in d["near"]
        )
        + ")"
        for d in ev["origin_losses"]
    ]
    print(f"origin stable on {ev['origin_stable']}; loses stability: " + "; ".join(losses), flush=True)
    print(
        f"events: origin unstable {ev['origin_unstable']}, pitchfork {ev['pitchfork']}, C+- from {ev['mirror_pair_from']}, homoclinic {ev['homoclinic']}, the branches chaotic from {ev['branch_chaos_+']} (+) {ev['branch_chaos_-']} (-), Hopf {ev['hopf']},"
        f" chaos from {ev['chaos_from']}, leaves from {ev['leaves_from']}; {ev['seconds']} s",
        flush=True,
    )
    return ev, checks


def run_lorenz_full_seeds(cfg, out: OutputDir, workers, smoke):
    """Fig. 1 over reservoir seeds: A_0 changes, and with it the eigenvectors that make W_in; nothing else. For every seed, each of
    the ``methods`` (the line and the gain, on grids coarser than Fig. 1's) run by the same code as Fig. 1 (run_lorenz_full) with the
    run's configs, each laid out as a Fig. 1 run in outputs/<group>/<run>/s<kk>/<method>/ (not committed; the seed's figure:
    scripts/plot_lorenz_route.py --line <group>/<run>/s<kk>/line --gain <group>/<run>/s<kk>/gain). Writes seeds.csv (the events of
    every seed and method; of the homoclinic explosion, the lowest interval of each branch), seeds.json (the same with the label of every grid point and the readouts' solves) and summary.json
    (each event over the seeds)."""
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
    res_rows = []
    for s in seeds:
        for m, spec in cfg["methods"].items():
            c = {k: v for k, v in cfg.items() if k not in ("methods", "seeds")}
            c.update(spec, kind="lorenz_full", experiment=f"{out.name}/s{s:02d}/{m}")
            c["rc"] = dict(cfg["rc"], reservoir=dict(cfg["rc"]["reservoir"], seed=int(s)))
            ev, checks = run_lorenz_full(c, OutputDir(c["experiment"]), workers, smoke)
            if spec["method"] == "gain":  # where the training points sit: eps = 1 on the gain axis
                top = 1.0
            elif spec["method"] == "line":
                top = max(float(v) for v in spec["train_points"])
            else:
                raise ValueError(f"unknown method {spec['method']!r}")
            res_rows.append(
                {
                    "seed": int(s),
                    "method": m,
                    "fits": checks,
                    "events": ev,
                    HOPF_KEYS[0]: first_above(ev["hopf_C+"], top),
                    HOPF_KEYS[1]: first_above(ev["hopf_C-"], top),
                }
            )
            print(
                f"== seed {s:2d} {m}: origin stable {ev['origin_stable']}, loses stability {[(d['between'], d['kind']) for d in ev['origin_losses']]},"
                f" homoclinic + {ev['homoclinic_+'][:1]} - {ev['homoclinic_-'][:1]}, Hopf C+ {ev['hopf_C+']} C- {ev['hopf_C-']}, chaos from {ev['chaos_from']}, leaves from {ev['leaves_from']}",
                flush=True,
            )
    out.write_json("seeds.json", {"seeds": seeds, "rows": res_rows})
    out.write_csv("seeds.csv", [route_tables.seed_row(r, HOPF_KEYS) for r in res_rows])
    summ = {"seeds": seeds, "seconds": round(time.time() - t0, 1)}
    for m in cfg["methods"]:
        rr = [r for r in res_rows if r["method"] == m]
        summ[m] = route_tables.method_summary(rr, HOPF_KEYS)
        print(
            f"== {m}: origin never stable {summ[m]['origin_never_stable']}/{len(rr)}; "
            + "; ".join(
                f"{k} {d['found']}/{d['of']} median {d['median']} [{d['min']}, {d['max']}]"
                for k, d in summ[m].items()
                if isinstance(d, dict) and "found" in d
            ),
            flush=True,
        )
    out.write_json("summary.json", summ)
    print(f"done in {summ['seconds']} s", flush=True)


def first_above(xs, x0):
    """The first of the crossings ``xs`` above ``x0`` (the training points' end of the sweep), or None."""
    return next((x for x in sorted(xs) if x > x0), None)


BRANCH_NAMES = {"+": "plus", "-": "minus"}  # the name of a branch in raw/branches.npz


def run_lorenz_full_branches(cfg, out: OutputDir, workers, smoke):
    """The separatrix method drawn: the line at a few rho (``points``), each read as a ``lorenz_full`` line reads it, with the two
    branches of the origin's unstable manifold kept whole (the classifier's ``separatrix`` entry with ``keep_orbits``; nothing
    else changes, so the tables are the line's rows at these rho). Writes points.csv, fixed_points.csv, maxima.csv,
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
    _init_full(cfg)
    out.snapshot(
        cfg,
        {
            "n_points": len(xs),
            "workers": workers,
            "smoke": smoke,
            "reservoir": _F["res"].hp,
            "checks": _fits(),
            "box": _F["box"].as_dict(),
        },
    )
    print(f"Lorenz, full observation, the branches of the line at rho {[float(x) for x in xs]}", flush=True)
    t0 = time.time()
    rows, secs, orbits = [], {}, {}
    with ProcessPoolExecutor(max_workers=min(workers, len(xs)), initializer=_init_full, initargs=(cfg,)) as ex:
        for k, (row, sec, _) in enumerate(ex.map(_job_full, [(cfg, float(x)) for x in xs], chunksize=1)):
            for b in row["separatrix"]:
                if "orbit" in b:
                    orbits[f"branch_{k}_{BRANCH_NAMES[b['branch']]}"] = np.asarray(b.pop("orbit"), np.float32)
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
