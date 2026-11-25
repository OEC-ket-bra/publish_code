"""Fig. 3 -- the Lorenz system observed through x alone (configs/lorenz_partial_observe/): the kinds

* ``lorenz_partial``       -- one sweep along rho, ``method`` line (the models of two training points mixed along rho) or truth (the
  target along rho), every grid point read by the one procedure of the Lorenz route, as in Fig. 1; for the line, also whether its
  two training-point models reproduce their training points, and the class of its route;
* ``lorenz_partial_seeds`` -- the line over reservoir seeds (A_0 and the direction of W_in change, nothing else), each seed run by
  the same code and laid out as a run in outputs/<group>/<run>/s<kk>/line/ (not committed), and their events, verdicts and classes.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rcbif.configuration_reservoir import build_reservoir
from rcbif.io import OUTPUTS, OutputDir, make_grid
from rcbif.lorenz_partial_observe import pred_point, routes, tables, train_point
from rcbif.lorenz_partial_observe.setup import Setup
from rcbif.lorenz_route import events
from rcbif.lorenz_route import tables as route_tables
from rcbif.lorenz_route.point import point_row
from rcbif.run_reservoir import even_rows, reach_of

# the Hopf point of C+ / C- a seed study reports of every seed: the crossing nearest the target's (the training points lie above it)
HOPF_KEYS = ("hopf_C+_nearest", "hopf_C-_nearest")

_F = {}  # the setup, the reservoir and the training-point models of the current sweep, in each process


def _init(cfg, models):
    """In each process of a sweep: the setup and, for the line, the reservoir and the two training-point models (W_out, the
    training states, the samples they predict) -- trained once, by the caller."""
    _F.clear()
    _F["method"] = cfg["method"]
    _F["setup"] = Setup.from_config(cfg)
    if cfg["method"] == "truth":
        return
    _F["res"] = build_reservoir(cfg["rc"]["reservoir"], n_inputs=1)
    _F["train_points"] = [float(v) for v in cfg["train_points"]]
    _F["models"] = models


def _job(x):
    """One grid point: the row of points.csv (with the fixed points, the moving eigenvalues and the separatrix rows), the |x| maxima
    of the rank-1 attractor and its tail."""
    setup = _F["setup"]
    t0 = time.time()
    if _F["method"] not in ("truth", "line"):
        raise ValueError(f"unknown method {_F['method']!r}")
    if _F["method"] == "truth":
        out = pred_point.measure_truth(setup, x)
        me = []
    elif _F["method"] == "line":
        res = _F["res"]
        rA, rB = _F["train_points"]
        (WA, SA, TA), (WB, SB, TB) = _F["models"][rA], _F["models"][rB]
        out = pred_point.measure_line(
            setup,
            res,
            WA,
            WB,
            rA,
            rB,
            x,
            even_rows(np.vstack([SA, SB]), setup.n_starts),
            max(reach_of(TA), reach_of(TB)),
            np.vstack([TA, TB]),
        )
        s_ = (x - rA) / (rB - rA)
        me = res.moving_eigs((1.0 - s_) * WA + s_ * WB)
    row, _, tail = point_row(out, x)
    row["labels"] = "|".join(a["label"] for a in out["attractors"])  # every attractor's label, in rank order
    row["moving_eigs"] = [complex(v) for v in me]
    row["seconds"] = round(time.time() - t0, 1)
    row["separatrix"] = [dict(r, x=float(x)) for r in out.get("separatrix", [])]
    return row, pred_point.abs_x_maxima(tail), (None if tail is None else np.asarray(tail, np.float32))


def nearest(xs, x0):
    """The one of the crossings ``xs`` nearest ``x0``, or None."""
    return min(xs, key=lambda x: abs(x - x0)) if xs else None


def run_lorenz_partial(cfg, out: OutputDir, workers, smoke):
    """Lorenz observed through x along rho: ``method`` line (the two training-point models mixed along rho) or truth (the target
    along rho); every point read by the one procedure. Writes points.csv, fixed_points.csv, maxima.csv (|x| maxima of the rank-1
    attractor), root_locus.csv, events.json, separatrix.csv; for the line spectrum.csv
    (:meth:`rcbif.configuration_reservoir.Reservoir.spectrum_rows`) and train_point_models.csv / .json (the two models: their
    checks and whether each reproduces its training point), and in events.json the class of the route; raw/tails.npz (the rank-1
    attractor's orbit at every grid point)."""
    rA, rB = (float(v) for v in cfg["train_points"])
    xs = make_grid(**cfg["grid"])
    if smoke:  # a few grid points around the training points, and a short horizon for the target's exponents there
        xs = make_grid(rA - 2.0, rB + 1.0, 1.0)
        cfg = dict(cfg, rc=dict(cfg["rc"], records=dict(cfg["rc"]["records"], truth_tu=100.0)))
    setup = Setup.from_config(cfg)
    truth = cfg["method"] == "truth"
    extra = {
        "transient_steps": setup.transient_steps,
        "n_points": len(xs),
        "workers": workers,
        "smoke": smoke,
    }
    models, model_rows, checks = {}, [], {}
    if not truth:
        for rho in (rA, rB):  # a training-point model is judged by the sweep's reading at its rho
            if not np.any(np.abs(xs - rho) < 1e-9):
                raise ValueError(f"the training point rho = {rho:g} is not a point of the grid")
        res = build_reservoir(cfg["rc"]["reservoir"], n_inputs=1)
        for rho in (rA, rB):
            t0 = time.time()
            row, w_out, S, T = train_point.train(setup, res, rho)
            row["seconds"] = round(time.time() - t0, 1)
            models[rho] = (w_out, S, T)
            model_rows.append(row)
        checks = {f"{r['rho']:g}": {"fit": r["fit"], "reach": r["reach"], "readout": r["readout"]} for r in model_rows}
        extra.update(reservoir=res.hp, checks=checks)
    out.snapshot(cfg, extra)
    print(
        f"Lorenz, x observed, {cfg['method']}: {len(xs)} points ({xs[0]:g}..{xs[-1]:g})"
        + (
            ""
            if truth
            else f", training points {cfg['train_points']}, fits { {k: v['fit'] for k, v in checks.items()} }"
        ),
        flush=True,
    )
    t0 = time.time()
    rows, secs, tails = [], {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(cfg, models)) as ex:
        for k, (row, sec, tail) in enumerate(ex.map(_job, [float(x) for x in xs], chunksize=1)):
            rows.append(row)
            secs[f"sec_{k:05d}"] = sec
            if tail is not None:
                tails[f"tail_{k:05d}"] = tail
    ev = events.full_events(rows, setup.pair_judged, setup.mirror_tol, setup.th.saturation)
    route = None
    if not truth:
        for r in model_rows:
            k = int(np.argmin(np.abs(xs - r["rho"])))
            train_point.judge(r, rows[k], tails.get(f"tail_{k:05d}"), setup.reproduction)
        cls, description, flags = routes.route_class(rows, rA, rB, setup.end_of_chaos, setup.chaos_end_tol)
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
    if not truth:  # the reservoir's spectrum and the two training-point models
        out.write_csv("spectrum.csv", res.spectrum_rows([models[rA][0], models[rB][0]]))
        out.write_json("train_point_models.json", {"rows": model_rows})
        out.write_csv("train_point_models.csv", [{**tables.model_row(r), "seconds": r["seconds"]} for r in model_rows])
        for r in model_rows:
            print(
                f"  training-point model at rho {r['rho']:g}: {'reproduces' if r['success'] else 'FAILS'}, label {r['label']}, "
                f"readout rank {r['readout']['rank']}, fit {r['fit']:.2e}, VPT from the training start {r['vpt_from_start_LT']:.1f} LT",
                flush=True,
            )
    print("labels: " + ", ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in rows).most_common()), flush=True)
    losses = [
        f"{d['between']} {d['kind']} ({d['multiplier']}, {len(d['new_fixed_points'])} new next to it"
        + (
            f"; the pair at {d['judged_at']}: size {d['pair_size']}, asymmetry {d['pair_asymmetry']}"
            if "judged_at" in d
            else ""
        )
        + ")"
        for d in ev["origin_losses"]
    ]
    print(f"origin stable on {ev['origin_stable']}; loses stability: " + "; ".join(losses), flush=True)
    print(
        f"events: origin unstable {ev['origin_unstable']}, pitchfork {ev['pitchfork']}, C+- from {ev['mirror_pair_from']}, homoclinic {ev['homoclinic']}, the branches chaotic from {ev['branch_chaos_+']} (+) {ev['branch_chaos_-']} (-), Hopf {ev['hopf']},"
        f" chaos from {ev['chaos_from']}, leaves from {ev['leaves_from']}"
        + ("" if truth else f"; route {ev['route_class']}: {ev['route_description']}")
        + f"; {ev['seconds']} s",
        flush=True,
    )
    return ev, checks, model_rows, route


def run_lorenz_partial_seeds(cfg, out: OutputDir, workers, smoke):
    """Fig. 3 over reservoir seeds: A_0 changes, and with it the direction of W_in; nothing else. For every seed, each of the
    ``methods`` (the line, on a grid coarser than Fig. 3's) run by the same code as Fig. 3 (run_lorenz_partial) with the run's
    configs, each laid out as a Fig. 3 run in outputs/<group>/<run>/s<kk>/<method>/ (not committed). Writes seeds.csv (the
    events, the verdicts of the two training-point models and the route of every seed), seeds.json (the same with the label of
    every grid point), train_point_models.csv (the two models of every seed) and summary.json (each event over the seeds, the
    seeds of each class and the share of class A)."""
    seeds = list(range(cfg["seeds"][0], cfg["seeds"][1] + 1))
    if smoke:
        seeds = seeds[:2]
    truth = json.loads((OUTPUTS / cfg["truth"] / "metrics" / "events.json").read_text(encoding="utf-8"))
    out.snapshot(cfg, {"seeds": seeds, "workers": workers, "smoke": smoke})
    print(
        f"Fig. 3 over {len(seeds)} seeds: "
        + ", ".join(f"{m} {spec['grid']}" for m, spec in cfg["methods"].items())
        + f", {workers} workers",
        flush=True,
    )
    t0 = time.time()
    rho_hopf = Setup.from_config(cfg).rho_hopf
    res_rows = []
    for s in seeds:
        for m, spec in cfg["methods"].items():
            c = {k: v for k, v in cfg.items() if k not in ("methods", "seeds", "truth")}
            c.update(spec, kind="lorenz_partial", experiment=f"{out.name}/s{s:02d}/{m}")
            c["rc"] = dict(cfg["rc"], reservoir=dict(cfg["rc"]["reservoir"], seed=int(s)))
            ev, checks, models, route = run_lorenz_partial(c, OutputDir(c["experiment"]), workers, smoke)
            res_rows.append(
                {
                    "seed": int(s),
                    "method": m,
                    "fits": checks,
                    "events": ev,
                    HOPF_KEYS[0]: nearest(ev["hopf_C+"], rho_hopf),
                    HOPF_KEYS[1]: nearest(ev["hopf_C-"], rho_hopf),
                    "models": [{k: r[k] for k in tables.MODEL_KEYS} for r in models],
                    "route": route,
                }
            )
            print(
                f"== seed {s:2d} {m}: training points {'/'.join('OK' if r['success'] else 'bad' for r in models)}, homoclinic + {ev['homoclinic_+'][:1]} - {ev['homoclinic_-'][:1]},"
                f" Hopf C+ {ev['hopf_C+']} C- {ev['hopf_C-']}, chaos from {ev['chaos_from']}, leaves from {ev['leaves_from']}, route {route['class']}: {route['route']}",
                flush=True,
            )
    out.write_json(
        "seeds.json",
        {
            "seeds": seeds,
            "truth_line": {k: truth.get(k) for k in ("origin_unstable", "homoclinic", "hopf", "chaos_from")},
            "rows": res_rows,
        },
    )
    out.write_csv(
        "seeds.csv",
        [{**route_tables.seed_row(r, HOPF_KEYS), **tables.route_columns(r["models"], r["route"])} for r in res_rows],
    )
    out.write_csv(
        "train_point_models.csv",
        [
            {"seed": r["seed"], "model": "AB"[k], **tables.model_row(q)}
            for r in res_rows
            for k, q in enumerate(r["models"])
        ],
    )
    summ = {"seeds": seeds, "seconds": round(time.time() - t0, 1)}
    for m in cfg["methods"]:
        rr = [r for r in res_rows if r["method"] == m]
        summ[m] = {**route_tables.method_summary(rr, HOPF_KEYS), **tables.class_summary(rr)}
        print(
            f"== {m}: classes "
            + "; ".join(f"{k}: {len(v)}" for k, v in summ[m]["classes"].items())
            + f"; A {len(summ[m]['class_A'])}/{len(rr)} of all seeds, both training-point models pass {summ[m]['n_both_train_point_models_pass']}/{len(rr)},"
            f" of which A {len(summ[m]['class_A_given_train_point_pass'])}",
            flush=True,
        )
    out.write_json("summary.json", summ)
    print(f"done in {summ['seconds']} s", flush=True)


KINDS = {"lorenz_partial": run_lorenz_partial, "lorenz_partial_seeds": run_lorenz_partial_seeds}
