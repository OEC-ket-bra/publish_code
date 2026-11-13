"""Fig. 3 -- the Lorenz system observed through x (configs/lorenz_partial_observe/): the kinds

* ``pair``  -- the two training-point models (at rho_A and rho_B), then their mixture swept along rho(s) with every detail the
  bifurcation figure draws (labels, exponents, invariant-set maxima, fixed points, root locus, the target);
* ``seeds`` -- the pair over many reservoir seeds (A_0 and the direction of W_in change, nothing else): the route of every seed and
  its class, each seed also laid out as a pair run in outputs/<group>/<run>/s<kk>/ (not committed).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rcbif.configuration_reservoir import build_reservoir
from rcbif.io import OutputDir, make_grid
from rcbif.lorenz_partial_observe import events, pred_point, tables, train_point
from rcbif.lorenz_partial_observe.setup import Setup
from rcbif.run_reservoir import even_rows


# ------------------------------------------------------------------------------------------------------------ the pieces
def reservoir_from(cfg, seed=None):
    hp = cfg["rc"]["reservoir"] if seed is None else dict(cfg["rc"]["reservoir"], seed=int(seed))
    return build_reservoir(hp, n_inputs=1)


def _job_model(spec):
    """One training-point model (its own reservoir from the seed; cheap) at one rho."""
    cfg, seed, rho = spec
    t0 = time.time()
    setup = Setup.from_config(cfg)
    res = reservoir_from(cfg, seed)
    row, w_out, S = train_point.train(setup, res, rho)
    row["seed"] = int(seed)
    row["seconds"] = round(time.time() - t0, 1)
    return row, w_out, S


_G = {}  # the sweep's shared inputs in each worker process


def _init_point(G):
    _G.update(G)


def _job_point(rho):
    G = _G
    return pred_point.measure_point(
        G["setup"], G["res"], G["WA"], G["WB"], G["rA"], G["rB"], float(rho), G["starts"], G["reach"], G["shapes"]
    )


def sweep_one(setup, res, W, states, rA, rB, reach, shapes, grid, workers, stop):
    """The mixture of the two models W[rA], W[rB] swept over ``grid`` from starts spread over both models' training ``states``;
    ``workers`` > 1 measures the grid points in parallel."""
    G = dict(
        setup=setup,
        res=res,
        WA=W[rA],
        WB=W[rB],
        rA=rA,
        rB=rB,
        starts=even_rows(np.vstack([states[rA], states[rB]]), setup.n_starts),
        reach=reach,
        shapes=shapes,
    )
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_point, initargs=(G,)) as ex:
            return pred_point.sweep_pair(grid, rA, rB, _job_point, mapper=ex.map, batch=workers, stop=stop)
    _init_point(G)
    return pred_point.sweep_pair(grid, rA, rB, _job_point, stop=stop)


def _job_truth(spec):
    setup, rho, lyap, total_tu = spec
    return pred_point.truth_at(setup, rho, lyap, total_tu)


def target_on_grid(setup, grid, lyapunov_step, total_tu, ex):
    """The target at every grid point (:func:`rcbif.lorenz_partial_observe.pred_point.truth_at`), with its exponents at the
    multiples of ``lyapunov_step``, through the pool ``ex``: {rho: the target there}. It does not depend on the reservoir."""
    rhos = [float(v) for v in grid]
    jobs = [(setup, rho, abs(rho / lyapunov_step - round(rho / lyapunov_step)) < 1e-9, total_tu) for rho in rhos]
    return dict(zip(rhos, ex.map(_job_truth, jobs)))


def judge_models(setup, models, sweep):
    """The verdict of each training-point model, from the grid point of the sweep at its rho (:func:`rcbif.lorenz_partial_observe.train_point.judge`)."""
    for r in models:
        point = next(q for q in sweep if abs(q["rho"] - r["rho"]) < 1e-9)
        train_point.judge(r, point, setup.classifier["reproduction"])


def check_on_grid(grid, train_points):
    """The training points have to be grid points: their models are judged by the sweep's reading there."""
    for rho in train_points:
        if not np.any(np.abs(np.asarray(grid, float) - rho) < 1e-9):
            raise ValueError(f"the training point rho = {rho:g} is not a point of the grid")


# ------------------------------------------------------------------------------------------------------------- pair
def run_pair(cfg, out: OutputDir, workers, smoke):
    rA, rB = (float(v) for v in cfg["train_points"])
    setup = Setup.from_config(cfg)
    grid = make_grid(**cfg["grid"])
    truth_tu = float(setup.records["truth_tu"])
    if smoke:  # a short horizon for the target's exponents along the sweep (the training-point models keep theirs)
        grid = make_grid(rA - 2.0, rB + 1.0, 1.0)
        truth_tu = 100.0
    check_on_grid(grid, (rA, rB))
    gate = setup.lambda1_gate
    res = reservoir_from(cfg)
    res.save(out.raw / "net.npz")
    shape = tuple(cfg["shape_rhos"])
    shapes = {f"{rho:g}": pred_point.truth_shape(setup, rho, truth_tu) for rho in shape}
    print(
        f"pair ({rA:g}, {rB:g}): lambda_1 gate {gate:.6f}; grid {grid.min():g}..{grid.max():g} step {np.min(np.diff(grid)):g} ({grid.size} points), {workers} workers",
        flush=True,
    )
    t0 = time.time()
    rows, W, states = [], {}, {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for row, w_out, S in ex.map(_job_model, [(cfg, res.hp["seed"], rho) for rho in (rA, rB)]):
            rows.append(row)
            W[row["rho"]] = w_out
            states[row["rho"]] = S
    out.snapshot(
        cfg,
        {
            "reservoir": res.hp,
            "truth_tu": truth_tu,
            "grid": grid.tolist(),
            "readouts": {f"{r['rho']:g}": r["readout"] for r in rows},
            "workers": workers,
            "smoke": smoke,
        },
    )
    np.savez_compressed(
        out.raw / "models.npz",
        **{f"W_out_{rho:g}": W[rho] for rho in (rA, rB)},
        **{f"states_{rho:g}": states[rho] for rho in (rA, rB)},
        rhos=np.array([rA, rB]),
        Q=res.Q,
        R=res.R,
        C=res.C,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        truths = target_on_grid(setup, grid, float(cfg["truth_lyapunov_step"]), truth_tu, ex)
    reach = max(float(r["reach"]) for r in rows)
    sw = sweep_one(setup, res, W, states, rA, rB, reach, shapes, grid, workers, cfg["stop_when_all_diverged"])
    for q in sw:
        q["truth"] = truths[q["rho"]]
    judge_models(setup, rows, sw)
    for r in rows:
        print(
            f"  training-point model at rho {r['rho']:g}: {'reproduces' if r['success'] else 'FAILS'}, label {r['label']}, "
            f"readout rank {r['readout']['rank']}, fit {r['fit']:.2e}, VPT from the training start {r['vpt_from_start_LT']:.1f} LT",
            flush=True,
        )
    out.write_json("train_point_models.json", {"rows": rows})
    out.write_csv(
        "train_point_models.csv", [{"seed": r["seed"], **tables.model_row(r), "seconds": r["seconds"]} for r in rows]
    )
    ev = events.events(setup, sw, rA, rB, shape)
    cls, description, flags = events.route_class(ev, rA, rB, setup.end_of_chaos, setup.rho_hopf, setup.chaos_end_tol)
    ev.update(
        route_class=cls,
        route_description=description,
        flags=flags,
        route=events.route_string(events.segments(ev["labels"])),
        train_points=[rA, rB],
        M_A=res.M(W[rA])[0].tolist(),
        M_B=res.M(W[rB])[0].tolist(),
        R_eigenvalues=[[float(v.real), float(v.imag)] for v in np.linalg.eigvals(res.R)],
        invariant_residual=res.invariant_residual,
        seconds=round(time.time() - t0, 1),
    )
    out.write_json("events.json", ev)
    tables.write_sweep_tables(out, sw)
    out.write_csv("spectrum.csv", res.spectrum_rows([W[rA], W[rB]]))
    tables.save_orbits(out.raw / "sweep.npz", sw)
    for r in sw:
        les = [
            round(a["lambda1"], 2) if a["lambda1"] is not None and np.isfinite(a["lambda1"]) else None
            for a in r["attractors"]
        ]
        print(
            f"  rho {r['rho']:6.2f}: {r['label']:12s} attractors {[(a['rank'], a['label'], a['started_from']) for a in r['attractors']]}  LE1 {les}"
            f"  C+- {[(f['eq'], round(f['x'], 3), f['stable']) for f in r['fixed_points'] if f['eq'] in ('C+', 'C-')]}"
            f"  diverged {r['n_diverged']}/{r['n_starts']}",
            flush=True,
        )
    print(
        f"events: Hopf C+ {ev['hopf_C+']} C- {ev['hopf_C-']} | end of chaos {ev['end_of_chaos']} (chaos-free below {ev['chaos_free_below']}) | computed {ev['computed_range']} | {cls}: {description} | {ev['seconds']} s",
        flush=True,
    )


# ------------------------------------------------------------------------------------------------------------- seeds


def _job_seed(spec):
    """One seed of the seed study: the two training-point models, the sweep (the target is added by the caller), the events and
    the route."""
    cfg, seed, shapes, grid = spec
    t0 = time.time()
    rA, rB = (float(v) for v in cfg["train_points"])
    setup = Setup.from_config(cfg)
    res = reservoir_from(cfg, seed)
    rows, W, states = [], {}, {}
    for rho in (rA, rB):
        row, w_out, S = train_point.train(setup, res, rho)
        rows.append(row)
        W[rho] = w_out
        states[rho] = S
    reach = max(float(r["reach"]) for r in rows)
    sw = sweep_one(setup, res, W, states, rA, rB, reach, shapes, grid, 1, cfg["stop_when_all_diverged"])
    judge_models(setup, rows, sw)
    ev = events.events(setup, sw, rA, rB, tuple(cfg["shape_rhos"]))
    cls, description, flags = events.route_class(ev, rA, rB, setup.end_of_chaos, setup.rho_hopf, setup.chaos_end_tol)
    segs = events.segments(ev["labels"])
    return {
        "seed": int(seed),
        "models": [{k: r.get(k) for k in tables.MODEL_KEYS} for r in rows],
        "events": ev,
        "route_class": cls,
        "route_description": description,
        "flags": flags,
        "segments": segs,
        "route": events.route_string(segs),
        "rows": sw,
        "seconds": round(time.time() - t0, 1),
        "net": {"A": res.A, "W_in": res.W_in, "b": res.b, "Q": res.Q, "hp": json.dumps(res.hp)},
        "W_out": {f"{rho:g}": W[rho] for rho in (rA, rB)},
        "M_A": res.M(W[rA])[0].tolist(),
        "M_B": res.M(W[rB])[0].tolist(),
        "spectrum": res.spectrum_rows([W[rA], W[rB]]),
    }


def run_seeds(cfg, out: OutputDir, workers, smoke):
    rA, rB = (float(v) for v in cfg["train_points"])
    grid = make_grid(**cfg["grid"])
    seeds = list(range(cfg["seeds"][0], cfg["seeds"][1] + 1))
    if smoke:  # a short horizon for the target's exponents, everywhere
        seeds = seeds[:2]
        grid = make_grid(rA - 2.0, rB + 1.0, 1.0)
        cfg = dict(cfg, rc=dict(cfg["rc"], records=dict(cfg["rc"]["records"], truth_tu=100.0)))
    check_on_grid(grid, (rA, rB))
    setup = Setup.from_config(cfg)
    truth_tu = float(setup.records["truth_tu"])
    gate = setup.lambda1_gate
    shapes = {f"{rho:g}": pred_point.truth_shape(setup, rho, truth_tu) for rho in cfg["shape_rhos"]}
    out.snapshot(
        cfg,
        {
            "grid": grid.tolist(),
            "seeds": seeds,
            "workers": workers,
            "smoke": smoke,
        },
    )
    print(
        f"seed study: pair ({rA:g}, {rB:g}), {len(seeds)} seeds, grid {grid.min():g}..{grid.max():g} step {cfg['grid']['step']:g}, lambda_1 gate {gate:.6f}, {workers} workers",
        flush=True,
    )
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        truths = target_on_grid(setup, grid, float(cfg["truth_lyapunov_step"]), truth_tu, ex)
        print(f"the target at {len(truths)} grid points: {time.time() - t0:.0f} s", flush=True)
        res = list(ex.map(_job_seed, [(cfg, s, shapes, grid) for s in seeds]))
    for r in res:
        tables.write_seed_run(
            out.name,
            cfg,
            r,
            truths,
            rA,
            rB,
            {"grid": grid.tolist(), "smoke": smoke},
        )
        r.pop("M_A")
        r.pop("M_B")
        r.pop("spectrum")
        net = r.pop("net")
        W = r.pop("W_out")
        (out.raw / "seeds").mkdir(exist_ok=True)
        np.savez_compressed(out.raw / "seeds" / f"s{r['seed']}.npz", **net, **{f"W_out_{k}": v for k, v in W.items()})
        print(
            f"seed {r['seed']:2d} | training points {'/'.join('OK' if s['success'] else 'bad' for s in r['models'])} | Hopf C+ {r['events']['hopf_C+']} C- {r['events']['hopf_C-']}"
            f" | end of chaos {r['events']['end_of_chaos']} | {r['route_class']}: {r['route_description']} | {r['seconds']} s\n         route: {r['route']}",
            flush=True,
        )
    out.write_json("routes.json", {"train_points": [rA, rB], "seeds": res})
    out.write_csv("routes.csv", [tables.route_row(r) for r in res])
    out.write_csv(
        "train_point_models.csv",
        [{"seed": r["seed"], "model": "AB"[k], **tables.model_row(s)} for r in res for k, s in enumerate(r["models"])],
    )
    summary = tables.study_summary(res)
    summary["seconds"] = round(time.time() - t0, 1)
    out.write_json("summary.json", summary)
    print(
        "== classes: " + "; ".join(f"{k}: {len(v)} ({', '.join(map(str, v))})" for k, v in summary["classes"].items())
    )
    print(
        f"== A: {len(summary['class_A'])}/{len(res)} of all seeds; both training-point models pass "
        f"{summary['n_both_train_point_models_pass']}/{len(res)}, of which A {len(summary['class_A_given_train_point_pass'])}; "
        f"{summary['seconds']} s"
    )


KINDS = {"pair": run_pair, "seeds": run_seeds}
