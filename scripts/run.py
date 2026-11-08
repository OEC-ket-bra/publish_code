"""Run one experiment from a configuration file: the DATA side only (no figure is drawn here).

    python scripts/run.py configs/<group>/<run>.json [--smoke] [--workers N]

Kinds (``"kind"`` in the config):
    pair    two single models at the samples (rho_A, rho_B), then the mixture swept along rho(s) with every detail the
            bifurcation figure draws (labels, exponents, invariant-set maxima, fixed points, root locus, the target)
    seeds   the pair over many reservoir seeds (A_0 and W_in's direction only): the route of every seed and its class
    models  one single model at every rho of a list (the rho line): the reproduction checks of each
    pairs   every pair of successful single models of a ``models`` run, swept on a coarse grid: the events of each pair
    lorenz_full        Fig. 1: the fully observed Lorenz line (two samples mixed), gain (one sample at feedback gain eps) or target
    lorenz_full_seeds  Fig. 1 over reservoir seeds: the line and the gain of every seed by the same code, and their events
    rossler_*          Fig. 2: single models, the (a, c) plane and paths, sections, the analytic curves, the mixture's own fixed points tracked in c

Outputs go to outputs/<group>/<run>/metrics/ (committed: the numbers the paper quotes) and outputs/<group>/<run>/raw/ (not
tracked: reservoir, readouts, orbits); a seed study lays each seed out under outputs/<group>_seed/s<kk>/ (not tracked). ``--smoke``
runs a handful of grid points / seeds into outputs/smoke/<group>/<run>/; ``--seed`` and ``--strength`` into outputs/inspect/.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcbif import line, lorenz_x as L, routes, single  # noqa: E402
from rcbif.io import OUTPUTS, OutputDir, load_config  # noqa: E402
from rcbif import rossler_ac as R  # noqa: E402
from rcbif import rossler_plane as RP  # noqa: E402
from rcbif import lorenz_full as LF  # noqa: E402
from rcbif.preshape import PreshapedReservoir, build_preshaped, build_symmetric  # noqa: E402
from rcbif.windows import Windows  # noqa: E402


# ------------------------------------------------------------------------------------------------------ the pieces
def reservoir_from(cfg, seed=None):
    r = cfg["reservoir"]
    return build_preshaped(r["seed"] if seed is None else seed, gain=r["gain"], n=r["n"], sr=r["spectral_radius"],
                           theta=np.pi * r["theta_over_pi"], d_in=1, bias=r["bias"], rule=r["rule"])


def records_from(cfg):
    rec = dict(single.RECORDS); rec.update(cfg.get("records", {})); return rec


def grid_from(cfg):
    g = cfg["grid"]; return np.round(np.arange(g["lo"], g["hi"] + 1e-9, g["step"]), 6)


def _job_model(spec):
    """One single model (its own reservoir from the seed; cheap) at one rho."""
    cfg, seed, rho, gate = spec; t0 = time.time()
    res = reservoir_from(cfg, seed); row, w_out, S = single.train_at(res, rho, gate, records_from(cfg), Windows.from_config(cfg["windows"]))
    row["seed"] = int(seed); row["seconds"] = round(time.time() - t0, 1)
    return row, w_out, S


_G = {}


def _init_point(G):
    _G.update(G)


def _job_point(rho):
    G = _G
    return line.measure_point(G["res"], G["WA"], G["WB"], G["rA"], G["rB"], float(rho), G["starts"], G["reach"], G["gate"], G["windows"],
                              truth_shapes=G["truth"], detail=G["detail"], truth_lyap=abs(rho / G["truth_step"] - round(rho / G["truth_step"])) < 1e-9,
                              truth_tu=G["truth_tu"], listen_steps=G["listen"], transient_steps=G.get("transient_steps", 0), detail_truth=G.get("detail_truth", True))


def transient_steps_of(cfg):
    """The horizon of the long-transient test of chaotic attractors (``transient_check_tu`` in the config; 0 = off), in steps."""
    return int(round(float(cfg.get("transient_check_tu", 0.0)) / L.DT))


def sweep_one(res, W, rA, rB, rec, windows, gate, truth, grid, detail, truth_step, truth_tu, workers, stop, transient_steps=0, detail_truth=True):
    """The mixture of the two models W[rA], W[rB] swept over ``grid``; ``workers`` > 1 measures the grid points in parallel."""
    starts = line.training_starts(W["states"][rA], W["states"][rB]); reach = max(W["reach"][rA], W["reach"][rB])
    G = dict(res=res, WA=W[rA], WB=W[rB], rA=rA, rB=rB, starts=starts, reach=reach, gate=gate, windows=windows, truth=truth, detail=detail,
             truth_step=truth_step, truth_tu=truth_tu, listen=rec["warm_attractor"], transient_steps=transient_steps, detail_truth=detail_truth)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_point, initargs=(G,)) as ex:
            return line.sweep_pair(grid, rA, rB, _job_point, mapper=ex.map, batch=workers, stop=stop)
    _init_point(G)
    return line.sweep_pair(grid, rA, rB, _job_point, stop=stop)


def _job_truth(spec):
    """The target at one grid point (seed-independent: the seed study computes it once for all seeds)."""
    rho, lyap, total_tu = spec
    return line.truth_at(float(rho), lyap=bool(lyap), total_tu=float(total_tu))


SEED_DETAIL = ("xmax", "tails", "truth", "transient_xmax", "transient_tail")    # the orbits and maxima a seed's figure and gif draw


def _job_seed(spec):
    """One seed of the seed study: the two single models, the sweep (with the orbits and maxima of every point, for the seed's
    figure and gif; the target is added by the caller), the events and the route."""
    cfg, seed, gate, truth, grid = spec; t0 = time.time(); rA, rB = (float(v) for v in cfg["pair"])
    rec = records_from(cfg); windows = Windows.from_config(cfg["windows"]); res = reservoir_from(cfg, seed)
    rows, W = [], {"reach": {}, "states": {}}
    for rho in (rA, rB):
        row, w_out, S = single.train_at(res, rho, gate, rec, windows); rows.append(row); W[rho] = w_out; W["reach"][rho] = float(row["reach"]); W["states"][rho] = S
    sw = sweep_one(res, W, rA, rB, rec, windows, gate, truth, grid, True, 1.0, rec["truth_tu"], 1, cfg.get("stop_when_all_diverged", True), transient_steps_of(cfg),
                   detail_truth=False)
    ev = line.events(sw, rA, rB, tuple(cfg.get("shape_rhos", line.SHAPE_RHOS))); cls, flags = routes.route_class(ev, rA, rB); segs = routes.segments(ev["majority"])
    a_eigs = np.linalg.eigvals(res.a); r_eigs = np.linalg.eigvals(res.r)
    return {"seed": int(seed), "single": [{k: r.get(k) for k in ("rho", "regime", "success", "fit", "vpt_in_sample_LT", "vpt_mean_LT", "label", "tent_distance", "tent_coverage", "loop_ls", "W_out_norm", "M")} for r in rows],
            "events": ev, "route_class": cls, "flags": flags, "segments": segs, "route": routes.route_string(segs), "rows": sw, "seconds": round(time.time() - t0, 1),
            "net": {"A": res.a, "W_in": res.w_in, "b": res.b, "Q": res.q, "cfg": json.dumps(res.cfg)}, "W_out": {f"{rho:g}": W[rho] for rho in (rA, rB)},
            "M_A": res.M(W[rA])[0].tolist(), "M_B": res.M(W[rB])[0].tolist(),
            "spectrum": [{"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(np.min(np.abs(r_eigs - v)) < 1e-8)} for v in a_eigs]}


def write_seed_run(base, cfg, r, truths, rA, rB, extra):
    """One seed of the seed study laid out as a pair run, in outputs/<group>_seed/s<kk>/ (not committed): the tables and orbits
    that scripts/plot_partial_line.py and scripts/gif_partial_line.py read, with the target from the study's one computation per
    grid point. Strips the orbits from the seed's rows (routes.json keeps the readings only)."""
    o = OutputDir(f"{Path(base).parent}/s{r['seed']:02d}"); sw = r["rows"]
    for row in sw:
        row["truth"] = truths[row["rho"]]
    o.snapshot(dict(cfg, reservoir=dict(cfg["reservoir"], seed=r["seed"])), dict(extra, of=base, seed=r["seed"]))
    o.write_json("events.json", dict(r["events"], route_class=r["route_class"], flags=r["flags"], route=r["route"], pair=[rA, rB], M_A=r["M_A"], M_B=r["M_B"], seconds=r["seconds"]))
    write_sweep_tables(o, sw, rA, rB); o.write_csv("spectrum.csv", r["spectrum"]); o.write_json("single_models.json", {"rows": r["single"]})
    np.savez_compressed(o.raw / "sweep.npz", rhos=np.array([q["rho"] for q in sw]), **{f"tail_{i}_{k}": t for i, q in enumerate(sw) for k, t in enumerate(q["tails"])},
                        **{f"truth_x_{i}": q["truth"]["x"] for i, q in enumerate(sw)}, **{f"transient_{i}": q["transient_tail"] for i, q in enumerate(sw) if "transient_tail" in q})
    r["rows"] = [{k: v for k, v in q.items() if k not in SEED_DETAIL} for q in sw]


def _job_pair(spec):
    pair = spec; G = _G; rA, rB = pair
    sw = line.sweep_pair(G["grid"], rA, rB, lambda rho: line.measure_point(G["res"], G["W"][rA], G["W"][rB], rA, rB, float(rho), line.training_starts(G["states"][rA], G["states"][rB]),
                                                                            max(G["reach"][rA], G["reach"][rB]), G["gate"], G["windows"], truth_shapes=G["truth"], listen_steps=G["listen"],
                                                                            transient_steps=G.get("transient_steps", 0)),
                         stop=G["stop"])
    ev = line.events(sw, rA, rB, G["shape"]); cls, flags = routes.route_class(ev, rA, rB)
    return {"pair": [rA, rB], "category": line.category(rA, rB), "events": ev, "route_class": cls, "flags": flags, "route": routes.route_string(routes.segments(ev["majority"])), "rows": sw}


# ------------------------------------------------------------------------------------------------------- the tables
def model_summary(r):
    keys = ("rho", "seed", "regime", "success", "fit", "label", "vpt_in_sample_LT", "vpt_mean_LT", "vpt_min_LT", "tent_distance", "tent_coverage", "loop_sign_changes",
            "truth_sign_changes", "end_agree", "n_settled", "t_valid_median_tu", "W_out_norm", "M_norm", "seconds")
    out = {k: r.get(k) for k in keys}
    for j in range(3):
        out[f"loop_le{j + 1}"] = r["loop_ls"][j]; out[f"truth_le{j + 1}"] = r["truth_ls"][j]; out[f"M{j + 1}"] = r["M"][0][j]
    for eq in ("C+", "C-"):
        mm = r["multiplier_match"].get(eq) or {}; out[f"{eq}_pair_mod"] = (mm.get("pair") or [None])[0]; out[f"{eq}_stable"] = mm.get("stable")
    return out


def write_sweep_tables(out: OutputDir, rows, rA, rB, name=""):
    pts, atts, fps, locus, maxima, truth, trans = [], [], [], [], [], [], []
    for r in rows:
        rho = r["rho"]
        pts.append({"rho": rho, "s": r["s"], "label": r["label"], "n_starts": r["n_starts"], "n_diverged": r["n_diverged"], "n_saturated": r["n_saturated"], "n_attractors": r["n_attractors"],
                    "transient_chaos": bool(r.get("transients"))})
        for k, t in enumerate(r.get("transients", [])):
            lt = [v for v in (t.get("lifetimes") or []) if v is not None]
            trans.append({"rho": rho, "s": r["s"], "lambda1": t["lambda1"], "n_orbits": t["n_orbits"], "started_from": t["started_from"], "lands_on": t["lands_on"],
                          "n_tested": len(t.get("lifetimes") or []), "n_left": len(lt), "lifetime_median": float(np.median(lt)) if lt else None, "lifetime_max": float(np.max(lt)) if lt else None,
                          "lifetimes": np.asarray(lt, float)})
            if "transient_xmax" in r and k < len(r["transient_xmax"]):
                maxima.append({"rho": rho, "source": "transient", "label": "transient chaos", "values": np.asarray(r["transient_xmax"][k], float)})
        for k, a in enumerate(r["attractors"]):
            atts.append({"rho": rho, "s": r["s"], "rank": a["rank"], "label": a["label"], "le1": a["lambda1"], "le2": a["lambda2"], "le3": a["lambda3"], "period": a["period"],
                         "n_orbits": a["n_orbits"], "started_from": a["started_from"], "n_extensions": a["n_extensions"], "fixed_point_class": a["fixed_point_class"], "amplitude": a["amplitude"]})
            if "xmax" in r and k < len(r["xmax"]):
                maxima.append({"rho": rho, "source": f"rank{k + 1}", "label": a["label"], "values": np.asarray(r["xmax"][k], float)})
        for f in r["fixed_points"]:
            fps.append({"rho": rho, "x": f["x"], "eq": f["eq"], "stable": f["stable"], "saturation": f["saturation"], "pair_mod": (f["pair"] or [None, None])[0],
                        "pair_arg": (f["pair"] or [None, None])[1], "mod1": f["mods"][0], "mod2": f["mods"][1], "mod3": f["mods"][2]})
        for k, (re, im) in enumerate(r["moving_eigs"]):
            locus.append({"rho": rho, "s": r["s"], "k": k, "re": re, "im": im})
        if "truth" in r:
            tr = r["truth"]; les_t = tr["les"] if tr["les"] is not None else [float("nan")] * 3
            truth.append({"rho": rho, "kind": tr["kind"], "le1": les_t[0], "le2": les_t[1], "le3": les_t[2], "n_xmax": int(np.size(tr["xmax"]))})
            maxima.append({"rho": rho, "source": "truth", "label": tr["kind"], "values": np.asarray(tr["xmax"], float)})
    out.write_csv(f"points{name}.csv", pts); out.write_csv(f"attractors{name}.csv", atts); out.write_csv(f"fixed_points{name}.csv", fps); out.write_csv(f"root_locus{name}.csv", locus)
    out.write_csv(f"transients{name}.csv", trans)
    if maxima:
        out.write_csv(f"maxima{name}.csv", maxima); out.write_csv(f"truth{name}.csv", truth)


# ------------------------------------------------------------------------------------------------------- the kinds
def run_pair(cfg, out: OutputDir, workers, smoke):
    rA, rB = (float(v) for v in cfg["pair"]); rec = records_from(cfg); windows = Windows.from_config(cfg["windows"]); grid = grid_from(cfg)
    if smoke:
        grid = np.round(np.arange(rA - 2.0, rB + 1.0 + 1e-9, 1.0), 6); rec["truth_tu"] = 100.0
    gate = L.lambda1_gate(rec["truth_tu"]); res = reservoir_from(cfg); res.save(out.raw / "net.npz")
    shape = tuple(cfg.get("shape_rhos", line.SHAPE_RHOS)); truth = {f"{rho:g}": line.truth_shape(rho, total_tu=rec["truth_tu"]) for rho in shape}
    out.snapshot(cfg, {"lambda1_gate": gate, "reservoir": res.cfg, "windows": windows.__dict__, "records": rec, "grid": grid.tolist(), "workers": workers, "smoke": smoke})
    print(f"pair ({rA:g}, {rB:g}), seed {res.cfg['seed']}: lambda_1 gate {gate:.6f}; grid {grid.min():g}..{grid.max():g} step {np.min(np.diff(grid)):g} ({grid.size} points), {workers} workers", flush=True)
    t0 = time.time(); rows, W = [], {"reach": {}, "states": {}}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for row, w_out, S in ex.map(_job_model, [(cfg, res.cfg["seed"], rho, gate) for rho in (rA, rB)]):
            rows.append(row); W[row["rho"]] = w_out; W["reach"][row["rho"]] = float(row["reach"]); W["states"][row["rho"]] = S
    for r in rows:
        print(f"  single model at rho {r['rho']:g}: {r['regime']}, {'reproduces' if r['success'] else 'FAILS'}, label {r['label']}, {r['seconds']} s", flush=True)
    out.write_json("single_models.json", {"rows": rows}); out.write_csv("single_models.csv", [model_summary(r) for r in rows])
    np.savez_compressed(out.raw / "models.npz", **{f"W_out_{rho:g}": W[rho] for rho in (rA, rB)}, **{f"states_{rho:g}": W["states"][rho] for rho in (rA, rB)}, rhos=np.array([rA, rB]), Q=res.q, R=res.r, Cin=res.c_in)
    sw = sweep_one(res, W, rA, rB, rec, windows, gate, truth, grid, True, float(cfg.get("truth_lyapunov_step", 0.5)), rec["truth_tu"], workers, cfg.get("stop_when_all_diverged", True),
                   transient_steps_of(cfg))
    ev = line.events(sw, rA, rB, shape); cls, flags = routes.route_class(ev, rA, rB)
    a_eigs = np.linalg.eigvals(res.a); r_eigs = np.linalg.eigvals(res.r)
    ev.update(route_class=cls, flags=flags, route=routes.route_string(routes.segments(ev["majority"])), pair=[rA, rB], M_A=res.M(W[rA])[0].tolist(), M_B=res.M(W[rB])[0].tolist(),
              R_eigenvalues=[[float(v.real), float(v.imag)] for v in r_eigs], invariant_residual=res.invariant_residual, seconds=round(time.time() - t0, 1))
    out.write_json("events.json", ev); write_sweep_tables(out, sw, rA, rB)
    out.write_csv("spectrum.csv", [{"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(np.min(np.abs(r_eigs - v)) < 1e-8)} for v in a_eigs])
    np.savez_compressed(out.raw / "sweep.npz", rhos=np.array([r["rho"] for r in sw]), **{f"tail_{i}_{k}": t for i, r in enumerate(sw) for k, t in enumerate(r["tails"])}, **{f"truth_x_{i}": r["truth"]["x"] for i, r in enumerate(sw)},
                        **{f"transient_{i}": r["transient_tail"] for i, r in enumerate(sw) if "transient_tail" in r})
    for r in sw:
        print(f"  rho {r['rho']:6.2f}: {r['label']:12s} attractors {[(a['rank'], a['label'], a['started_from']) for a in r['attractors']]}  LE1 {[round(a['lambda1'], 2) if a['lambda1'] is not None and np.isfinite(a['lambda1']) else None for a in r['attractors']]}  C+- {line.c_pm_of(r['fixed_points'], r['rho'])}  diverged {r['n_diverged']}/{r['n_starts']}", flush=True)
    print(f"events: Hopf C+ {ev['hopf_C+']} C- {ev['hopf_C-']} | end of chaos {ev['end_of_chaos']} (chaos-free below {ev['chaos_free_below']}) | transient chaos {ev['transient_chaos']} | computed {ev['computed_range']} | {cls} | {ev['seconds']} s", flush=True)


def run_seeds(cfg, out: OutputDir, workers, smoke):
    rA, rB = (float(v) for v in cfg["pair"]); rec = records_from(cfg); grid = grid_from(cfg); seeds = list(range(cfg["seeds"][0], cfg["seeds"][1] + 1))
    if smoke:
        seeds = seeds[:2]; grid = np.round(np.arange(rA - 2.0, rB + 1.0 + 1e-9, 1.0), 6); rec["truth_tu"] = 100.0; cfg = dict(cfg, records=rec)
    gate = L.lambda1_gate(rec["truth_tu"]); shape = tuple(cfg.get("shape_rhos", line.SHAPE_RHOS)); truth = {f"{rho:g}": line.truth_shape(rho, total_tu=rec["truth_tu"]) for rho in shape}
    out.snapshot(cfg, {"lambda1_gate": gate, "records": rec, "grid": grid.tolist(), "seeds": seeds, "workers": workers, "smoke": smoke})
    print(f"seed study: pair ({rA:g}, {rB:g}), seeds {seeds[0]}-{seeds[-1]}, grid {grid.min():g}..{grid.max():g} step {cfg['grid']['step']:g}, lambda_1 gate {gate:.6f}, {workers} workers", flush=True)
    t0 = time.time(); step = float(cfg.get("truth_lyapunov_step", 0.5))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        truths = dict(zip([float(v) for v in grid], ex.map(_job_truth, [(float(v), abs(v / step - round(v / step)) < 1e-9, rec["truth_tu"]) for v in grid])))
        print(f"the target at {len(truths)} grid points: {time.time() - t0:.0f} s", flush=True)
        res = list(ex.map(_job_seed, [(cfg, s, gate, truth, grid) for s in seeds]))
    for r in res:
        write_seed_run(out.name, cfg, r, truths, rA, rB, {"lambda1_gate": gate, "records": rec, "grid": grid.tolist(), "smoke": smoke})
        r.pop("M_A"); r.pop("M_B"); r.pop("spectrum")
        net = r.pop("net"); W = r.pop("W_out"); (out.raw / "seeds").mkdir(exist_ok=True)
        np.savez_compressed(out.raw / "seeds" / f"s{r['seed']}.npz", **net, **{f"W_out_{k}": v for k, v in W.items()})
        print(f"seed {r['seed']:2d} | single {'/'.join('OK' if s['success'] else 'bad' for s in r['single'])} | Hopf C+ {r['events']['hopf_C+']} C- {r['events']['hopf_C-']} | end of chaos {r['events']['end_of_chaos']} | {r['route_class']} | {r['seconds']} s\n         route: {r['route']}", flush=True)
    out.write_json("routes.json", {"pair": [rA, rB], "seeds": res})
    out.write_csv("routes.csv", [{"seed": r["seed"], "single_A_ok": r["single"][0]["success"], "single_B_ok": r["single"][1]["success"], "hopf_C+": r["flags"]["hp"], "hopf_C-": r["flags"]["hm"],
                                  "end_of_chaos": r["flags"]["end_of_chaos"], "chaos_free_below": r["flags"]["chaos_free_below"], "below": r["flags"]["below"], "band": r["flags"]["band"],
                                  "upper_limit": r["flags"]["upper_limit"], "computed_lo": (r["flags"]["computed_range"] or [None, None])[0], "computed_hi": (r["flags"]["computed_range"] or [None, None])[1],
                                  "shape_ok": r["flags"]["shape_ok"], "route_class": r["route_class"], "route": r["route"], "seconds": r["seconds"]} for r in res])
    classes = {}
    for r in res:
        classes.setdefault(r["route_class"].split(":")[0] + (" (shape fails)" if "fails" in r["route_class"] else ""), []).append(r["seed"])
    both = [r["seed"] for r in res if all(s["success"] for s in r["single"])]; A_ok = [r["seed"] for r in res if r["route_class"].startswith("A") and "fails" not in r["route_class"]]
    summary = {"classes": classes, "n_seeds": len(res), "both_single_models_pass": both, "class_A_shape_ok": A_ok, "rate_all": len(A_ok) / len(res), "rate_given_single_pass": (len([s for s in A_ok if s in both]) / len(both)) if both else None, "seconds": round(time.time() - t0, 1)}
    out.write_json("summary.json", summary)
    print("== classes: " + "; ".join(f"{k}: {len(v)} ({', '.join(map(str, v))})" for k, v in sorted(classes.items())))
    print(f"== A with the shape right: {len(A_ok)}/{len(res)} of all seeds; {len([s for s in A_ok if s in both])}/{len(both)} of the seeds whose two single models pass; {summary['seconds']} s")


def run_models(cfg, out: OutputDir, workers, smoke):
    rec = records_from(cfg); rhos = [float(v) for v in cfg.get("rhos", L.RHOS_LINE)]
    if smoke:
        rhos = [v for v in rhos if v in (13.0, 28.0)] or rhos[:2]; rec["truth_tu"] = 100.0; cfg = dict(cfg, records=rec)
    gate = L.lambda1_gate(rec["truth_tu"]); res = reservoir_from(cfg); res.save(out.raw / "net.npz")
    out.snapshot(cfg, {"lambda1_gate": gate, "reservoir": res.cfg, "records": rec, "rhos": rhos, "workers": workers, "smoke": smoke})
    print(f"rho line, x only, seed {res.cfg['seed']}: {len(rhos)} rho, lambda_1 gate {gate:.6f}, {workers} workers", flush=True); t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        r = list(ex.map(_job_model, [(cfg, res.cfg["seed"], rho, gate) for rho in rhos]))
    rows = [x for x, _, _ in r]; W = {x["rho"]: w for x, w, _ in r}; St = {x["rho"]: S for x, _, S in r}
    np.savez_compressed(out.raw / "models.npz", **{f"W_out_{k:g}": v for k, v in W.items()}, **{f"states_{k:g}": v for k, v in St.items()}, rhos=np.array(rhos), Q=res.q, R=res.r, Cin=res.c_in)
    out.write_json("models.json", {"rows": rows}); out.write_csv("models.csv", [model_summary(x) for x in rows])
    for x in rows:
        print(f"  rho {x['rho']:5g} {x['regime'][:9]:9s} {'OK ' if x['success'] else 'bad'} fit {x['fit']:.1e} label {x.get('label') or '-':12s} LS {np.round(x['loop_ls'], 2).tolist()} truth {np.round(x['truth_ls'], 2).tolist()}", flush=True)
    print(f"== {sum(x['success'] for x in rows)}/{len(rows)} reproduce; {time.time() - t0:.0f} s")


def run_pairs(cfg, out: OutputDir, workers, smoke):
    src = OUTPUTS / cfg["models_experiment"]; d = json.load(open(src / "metrics" / "models.json", encoding="utf-8")); snap = json.load(open(src / "metrics" / "config_snapshot.json", encoding="utf-8"))
    rec = snap["records"]; windows = Windows.from_config(snap["config"]["windows"]); gate = snap["lambda1_gate"]; grid = grid_from(cfg)
    ok = sorted(r["rho"] for r in d["rows"] if r["success"]); pairs = list(itertools.combinations(ok, 2))
    if smoke:
        pairs = pairs[:3]; grid = np.round(np.arange(20.0, 30.0 + 1e-9, 1.0), 6)
    res = PreshapedReservoir.load(src / "raw" / "net.npz"); z = np.load(src / "raw" / "models.npz")
    shape = tuple(cfg.get("shape_rhos", line.SHAPE_RHOS)); truth = {f"{rho:g}": line.truth_shape(rho, total_tu=rec["truth_tu"]) for rho in shape}
    out.snapshot(cfg, {"lambda1_gate": gate, "models_snapshot": snap, "grid": grid.tolist(), "successful_models": ok, "n_pairs": len(pairs), "workers": workers, "smoke": smoke})
    G = dict(res=res, W={r: z[f"W_out_{r:g}"] for r in ok}, states={r: z[f"states_{r:g}"] for r in ok}, reach={r["rho"]: float(r["reach"]) for r in d["rows"] if r["success"]},
             truth=truth, gate=gate, windows=windows, grid=grid, shape=shape, stop=cfg.get("stop_when_all_diverged", True), listen=rec["warm_attractor"],
             transient_steps=transient_steps_of(cfg))
    print(f"pair scan: {len(ok)} successful models -> {len(pairs)} pairs x up to {grid.size} grid points, long-transient test {G['transient_steps']} steps, {workers} workers", flush=True); t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_point, initargs=(G,)) as ex:
        res_pairs = list(ex.map(_job_pair, pairs))
    summary = write_pairs(out, grid.tolist(), ok, res_pairs)
    for cat, s in summary.items():
        print(f"== {cat}: {s['n_pairs']} pairs | Hopf C+ found {s['hopf_C+']['found']}, median {s['hopf_C+']['median']} | both Hopf within 1 of 24.74: {s['hopf_ok']}"
              f" | interior failures {s['interior_failures']} | classes { {k: len(v) for k, v in s['classes'].items()} }")
    print(f"done in {time.time() - t0:.0f} s")


def pair_reading(p, q):
    """One grid point of a pair as metrics/pair_points.csv keeps it: the columns of a pair run's points.csv, every label present,
    lambda_1 of the rank-1 attractor, and for the tracked C+ / C- the modulus of its complex pair and its stability (the Hopf points
    are where the modulus crosses 1). The attractors, fixed points and transients in full are in raw/pairs_detail.json."""
    top = next((a for a in q["attractors"] if a["rank"] == 1), None)
    r = {"rho_A": p["pair"][0], "rho_B": p["pair"][1], "rho": q["rho"], "s": q["s"], "label": q["label"], "labels": q["labels"], "n_starts": q["n_starts"], "n_diverged": q["n_diverged"],
         "n_saturated": q["n_saturated"], "n_attractors": q["n_attractors"], "transient_chaos": bool(q.get("transients")), "le1": top["lambda1"] if top else None}
    for eq in ("C+", "C-"):
        t = line.track([q], eq); r[f"{eq}_pair_mod"] = t[0][1] if t else None; r[f"{eq}_stable"] = t[0][2] if t else None
    return r


def class_key(route_class):
    return route_class.split(":")[0] + (" (shape fails)" if "fails" in route_class else "")


def write_pairs(out, grid, ok, res_pairs):
    """The tables of a pair scan: raw/pairs_detail.json (every grid point in full; not tracked), metrics/pairs.json (the events,
    class and route of every pair), metrics/pairs.csv (one row per pair), metrics/pair_points.csv (one row per pair and grid point)
    and metrics/summary.json (per category: the pairs of each class, the Hopf points, the end of chaos)."""
    out.write_json("pairs_detail.json", {"grid": grid, "successful_models": ok, "pairs": res_pairs}, raw=True)
    out.write_json("pairs.json", {"grid": grid, "successful_models": ok, "pairs": [{k: v for k, v in p.items() if k != "rows"} for p in res_pairs]})
    out.write_csv("pair_points.csv", [pair_reading(p, q) for p in res_pairs for q in p["rows"]])
    out.write_csv("pairs.csv", [{"rho_A": p["pair"][0], "rho_B": p["pair"][1], "category": p["category"], "hopf_C+": p["flags"]["hp"], "hopf_C-": p["flags"]["hm"], "end_of_chaos": p["flags"]["end_of_chaos"],
                                 "chaos_free_below": p["flags"]["chaos_free_below"], "transient_chaos": np.asarray([t[0] for t in p["events"]["transient_chaos"]], float), "shape_ok": p["flags"]["shape_ok"],
                                 "chaos_onset": p["events"]["chaos_onset"], "upper_limit": p["events"]["upper_limit"], "interior_failures": p["events"]["interior_failures"], "interior_points": p["events"]["interior_points"],
                                 "tent28": (p["events"].get("tent28") or [None])[0], "computed_lo": p["events"]["computed_range"][0], "computed_hi": p["events"]["computed_range"][1], "route_class": p["route_class"], "route": p["route"]} for p in res_pairs])
    summary = {}
    for cat in ("pre-chaos", "mixed", "chaos"):
        rr = [p for p in res_pairs if p["category"] == cat]; cls = {}
        for p in rr:
            cls.setdefault(class_key(p["route_class"]), []).append(p["pair"])
        hop = {eq: [p["flags"][k] for p in rr if p["flags"][k] is not None] for eq, k in (("C+", "hp"), ("C-", "hm"))}
        ends = [p["flags"]["end_of_chaos"] for p in rr if p["flags"]["end_of_chaos"] is not None]
        summary[cat] = {"n_pairs": len(rr), "classes": dict(sorted(cls.items())),
                        **{f"hopf_{eq}": {"found": len(v), "median": float(np.median(v)) if v else None, "min": min(v, default=None), "max": max(v, default=None)} for eq, v in hop.items()},
                        "hopf_ok": sum(bool(p["flags"]["hopf_ok"]) for p in rr),
                        "end_of_chaos": {"found": len(ends), "median": float(np.median(ends)) if ends else None, "min": min(ends, default=None), "max": max(ends, default=None)},
                        "shape_ok": sum(bool(p["flags"]["shape_ok"]) for p in rr), "with_transient_chaos": sum(bool(p["events"]["transient_chaos"]) for p in rr),
                        "interior_failures": None if cat == "mixed" else [sum(p["events"]["interior_failures"] for p in rr), sum(p["events"]["interior_points"] for p in rr)]}
    out.write_json("summary.json", {"categories": summary})
    return summary


# ------------------------------------------------------------------------------------------- the Rossler plane: single models
def _rossler_reservoir(cfg, gain):
    r = cfg["reservoir"]
    return build_symmetric(r["seed"], gain=gain, n=r["n"], sr=r["spectral_radius"], d_in=3, bias=r["bias"], selection=r["selection"])


def _job_rossler_truth(spec):
    a, c = spec; t0 = time.time(); u = R.record(a, c)
    if u is None:
        return {"a": a, "c": c, "label": "record leaves", "seconds": 0.0}
    row = {"a": a, "c": c, **R.measure_truth(a, c, u)}; row["seconds"] = round(time.time() - t0, 1)
    return row


def _job_rossler_single(spec):
    cfg, gain, a, c = spec; t0 = time.time(); u = R.record(a, c)
    if u is None:
        return {"gain": gain, "a": a, "c": c, "label": "record leaves", "seconds": 0.0}
    row, _ = R.measure_single(_rossler_reservoir(cfg, gain), a, c, u); row["gain"] = gain; row["seconds"] = round(time.time() - t0, 1)
    return row


def coarse(label):
    return "periodic" if str(label).startswith("period") else str(label)


def run_rossler_models(cfg, out: OutputDir, workers, smoke):
    """Single models at a list of points of the Rossler (a, c) plane, for every input strength in the list: is each closed loop the
    target (the same reading of the same point)? The targets are read once."""
    if "grid" in cfg:                                   # a rectangular grid of (a, c) instead of a list of points
        ga, gc = cfg["grid"]["a"], cfg["grid"]["c"]
        pts = [(round(a, 6), round(c, 6)) for a in np.arange(ga[0], ga[1] + 1e-9, ga[2]) for c in np.arange(gc[0], gc[1] + 1e-9, gc[2])]
    else:
        pts = [tuple(map(float, p)) for p in cfg["points"]]
    gains = [float(g) for g in cfg["input_strengths"]]
    if smoke:
        pts, gains = pts[:2], gains[:1]
    out.snapshot(cfg, {"lambda1_gate": R.LAMBDA1_GATE, "windows": R.WINDOWS.__dict__, "record": R.RECORD, "dt": R.DT, "start": R.START, "workers": workers, "smoke": smoke})
    print(f"Rossler plane, single models: {len(pts)} points x {len(gains)} input strengths, {workers} workers", flush=True); t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        truth_f = [ex.submit(_job_rossler_truth, p) for p in pts]
        rc_f = [ex.submit(_job_rossler_single, (cfg, g, a, c)) for g in gains for a, c in pts]
        truth = [f.result() for f in truth_f]; rows = [f.result() for f in rc_f]
    tmap = {(t["a"], t["c"]): t for t in truth}
    for r in rows:
        t = tmap[(r["a"], r["c"])]; r["truth_label"] = t["label"]; r["truth_lambda1"] = t.get("lambda1")
        r["match"] = r["label"] == t["label"]; r["match_coarse"] = coarse(r["label"]) == coarse(t["label"])
    out.write_json("truth_points.json", {"rows": truth}); out.write_json("single_models.json", {"rows": rows})
    keys = ("gain", "a", "c", "truth_label", "label", "match", "match_coarse", "truth_lambda1", "lambda1", "rank2_label", "n_attractors", "n_diverged", "n_saturated",
            "fit", "vpt_lyapunov_times", "capped", "input_median", "input_p90", "state_median", "state_p90", "saturated_fraction", "reach", "seconds")
    out.write_csv("single_models.csv", [{k: r.get(k) for k in keys} for r in rows])
    summary = []
    for g in gains:
        rr = [r for r in rows if r["gain"] == g and r["label"] != "record leaves"]
        summary.append({"gain": g, "points": len(rr), "match": sum(r["match"] for r in rr), "match_coarse": sum(r["match_coarse"] for r in rr),
                        "diverged_or_saturated": sum(r["label"] in ("diverged", "saturated") for r in rr), "vpt_median_LT": float(np.median([r["vpt_lyapunov_times"] for r in rr])),
                        "fit_median": float(np.median([r["fit"] for r in rr])), "input_median": float(np.median([r["input_median"] for r in rr])),
                        "state_median": float(np.median([r["state_median"] for r in rr])), "saturated_fraction_max": float(np.max([r["saturated_fraction"] for r in rr]))})
    out.write_csv("summary.csv", summary)
    for t in truth if len(pts) <= 30 else []:
        print(f"  truth ({t['a']:g}, {t['c']:g}): {t['label']}  lambda1 {t.get('lambda1')}  ({t['seconds']} s)", flush=True)
    for r in (rows if len(pts) <= 30 else [r for r in rows if not r.get("match", True)]):
        print(f"  gain {r['gain']:g} ({r['a']:g}, {r['c']:g}): RC {r['label']:12s} truth {r['truth_label']:12s} {'=' if r['match'] else ('~' if r['match_coarse'] else 'X')} | fit {r.get('fit', float('nan')):.1e} VPT {r.get('vpt_lyapunov_times', float('nan')):.1f} LT | input {r.get('input_median', float('nan')):.3f} state {r.get('state_median', float('nan')):.3f} sat {r.get('saturated_fraction', float('nan')):.3f}", flush=True)
    for s_ in summary:
        print(f"== gain {s_['gain']:g}: match {s_['match']}/{s_['points']} (coarse {s_['match_coarse']}), diverged/saturated {s_['diverged_or_saturated']}, VPT median {s_['vpt_median_LT']:.1f} LT, fit median {s_['fit_median']:.1e}, input median {s_['input_median']:.3f}, state median {s_['state_median']:.3f}, max saturated fraction {s_['saturated_fraction_max']:.3f}")
    print(f"done in {time.time() - t0:.0f} s")


# --------------------------------------------------------------------------------------------- the Rossler plane: truth and mixture
_T = {}


def _init_triangle(cfg):
    if cfg.get("model", "truth") != "truth" and "tri" not in _T:
        _T["tri"] = RP.Triangle(_rossler_reservoir(cfg, float(cfg["input_strength"])), cfg["triangle"])


def _job_plane(spec):
    cfg, a, c = spec; t0 = time.time()
    if cfg.get("model", "truth") == "truth":
        row, end, sec = RP.measure_truth_point(a, c)
    else:
        _init_triangle(cfg); row, end, sec = RP.measure_mixture_point(_T["tri"], a, c)
        row["moving_eigs"] = [complex(v) for v in _T["tri"].moving_eigs(a, c)]
    row["seconds"] = round(time.time() - t0, 1)
    return row, (None if end is None else np.asarray(end, np.float64)), np.asarray(sec, np.float32)


def grid_points(g):
    ga, gc = g["a"], g["c"]
    return [(round(float(a), 6), round(float(c), 6)) for a in np.arange(ga[0], ga[1] + 1e-9, ga[2]) for c in np.arange(gc[0], gc[1] + 1e-9, gc[2])]


def path_points(p):
    """Points along a segment from ``start`` to ``end`` (in (a, c)), ``n`` of them: (a, c, t)."""
    A, B = np.asarray(p["start"], float), np.asarray(p["end"], float); t = np.linspace(0.0, 1.0, int(p["n"]))
    return [(round(float(A[0] + s * (B[0] - A[0])), 9), round(float(A[1] + s * (B[1] - A[1])), 9)) for s in t], t


def run_rossler_plane(cfg, out: OutputDir, workers, smoke):
    """The Rossler (a, c) plane (``grid``) or a segment through it (``path``), read point by point by the one procedure: the target
    (``model: truth``) or the barycentric mixture of the triangle's three vertex models (``model: mixture``). Writes plane.csv (labels,
    exponents, the P1 / P2 census; for the mixture its weights and the moving eigenvalues), for the mixture spectrum.csv (the reservoir's
    eigenvalues, flagged where the closed loop moves them), and raw/attractors.npz (the rank-1 attractor's end state and the x maxima of
    its tail at every point; the maxima also as metrics/maxima.csv on a path)."""
    if "path" in cfg:
        pts, ts = path_points(cfg["path"])
    else:
        pts = grid_points(cfg["grid"]); ts = None
    if smoke:
        pts = pts[:: max(1, len(pts) // 12)][:12]; ts = None if ts is None else ts[:: max(1, len(ts) // 12)][:12]
    extra = {"lambda1_gate": R.LAMBDA1_GATE, "windows": R.WINDOWS.__dict__, "record": R.RECORD, "dt": R.DT, "start": R.START, "n_points": len(pts), "workers": workers, "smoke": smoke}
    if cfg.get("model", "truth") != "truth":
        _init_triangle(cfg); extra["vertices"] = _T["tri"].vertex_rows; extra["reach"] = _T["tri"].reach
    out.snapshot(cfg, extra)
    if cfg.get("model", "truth") != "truth":                # the reservoir's spectrum, flagged where the closed loop moves it (the root locus figure)
        res = _T["tri"].res; a_eigs = np.linalg.eigvals(res.a); r_eigs = np.linalg.eigvals(res.r)
        out.write_csv("spectrum.csv", [{"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(np.min(np.abs(r_eigs - v)) < 1e-8)} for v in a_eigs])
    print(f"Rossler plane ({cfg.get('model', 'truth')}): {len(pts)} points, {workers} workers", flush=True); t0 = time.time(); rows, ends, secs, maxima = [], {}, {}, []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_triangle, initargs=(cfg,)) as ex:
        for k, (row, end, sec) in enumerate(ex.map(_job_plane, [(cfg, a, c) for a, c in pts], chunksize=2)):
            row["index"] = k
            if ts is not None:
                row["t"] = float(ts[k]); maxima.append({"t": float(ts[k]), "a": row["a"], "c": row["c"], "label": row["label"], "values": np.asarray(sec, float)})
            rows.append(row)
            if end is not None:
                ends[f"end_{k:05d}"] = end
            secs[f"sec_{k:05d}"] = sec
            if (k + 1) % 200 == 0 or k + 1 == len(pts):
                print(f"  {k + 1}/{len(pts)} [{time.time() - t0:.0f} s]", flush=True)
    out.write_csv("plane.csv", rows); np.savez_compressed(out.raw / "attractors.npz", ac=np.array(pts), **ends, **secs)
    if maxima:
        out.write_csv("maxima.csv", maxima)
    from collections import Counter
    print("labels: " + ", ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in rows).most_common()) + f"; done in {time.time() - t0:.0f} s", flush=True)


def _job_sections_loop(spec):
    cfg, a, c, end, tail = spec
    _init_triangle(cfg); xs, ys, tl = RP.loop_sections(_T["tri"].loop(a, c), end, a, c, tail=tail)
    if xs is None:
        return {"a": a, "c": c, "kind_y": "diverged"}, None, None, None
    return {"a": a, "c": c, **RP.section_row(xs, ys)}, xs.astype(np.float32), ys.astype(np.float32), (None if tl is None else tl.astype(np.float32))


def run_rossler_sections(cfg, out: OutputDir, workers, smoke):
    """The long sections of every chaotic or unresolved point of a plane (or path) experiment ``of`` (``points: all``: of every point
    with an end state), and the extrema counts of their first-return maps (x maxima; Barrio's section -y at x = x_P2, dx/dt > 0): spiral /
    screw / funnel / banded. The target is integrated from the rank-1 attractor's end state as one batch (2000 x maxima per point, at most
    15000 tu, 500 tu discarded); the mixture's loop runs 250000 steps from its end state (the first 10000 dropped). With ``tail`` (steps)
    the orbit's last states go to raw/sections.npz too (tail_<index>; the animated line)."""
    src = OUTPUTS / cfg["of"]; rows = list(csv_rows(src / "metrics" / "plane.csv")); snap = json.load(open(src / "metrics" / "config_snapshot.json", encoding="utf-8"))
    z = np.load(src / "raw" / "attractors.npz"); model = snap["config"].get("model", "truth"); tail = int(cfg.get("tail", 0))
    every = cfg.get("points", "chaotic") == "all"
    sel = [r for r in rows if (every or r["label"] in ("chaotic", "unresolved")) and f"end_{int(r['index']):05d}" in z.files]
    if smoke:
        sel = sel[:6]
    out.snapshot(cfg, {"of": cfg["of"], "model": model, "n_points": len(sel), "points": "all" if every else "chaotic / unresolved", "tail": tail, "eta": RP.ETA, "workers": workers, "smoke": smoke})
    print(f"sections of {cfg['of']} ({model}): {len(sel)} {'points' if every else 'chaotic / unresolved points'}", flush=True); t0 = time.time(); res, raws = [], {}
    if model == "truth":
        a = np.array([float(r["a"]) for r in sel]); c = np.array([float(r["c"]) for r in sel]); st = np.array([z[f"end_{int(r['index']):05d}"] for r in sel])
        for lo in range(0, len(sel), 500):                                  # batches of 500 points
            xs, ys, dead, tails = RP.truth_sections(a[lo: lo + 500], c[lo: lo + 500], st[lo: lo + 500], tail=tail)
            for i in range(len(xs)):
                k = lo + i; r = {"index": int(sel[k]["index"]), "a": float(a[k]), "c": float(c[k])}
                r.update({"kind_y": "escaped"} if dead[i] else RP.section_row(xs[i], ys[i])); res.append(r)
                raws[f"x_{int(sel[k]['index']):05d}"] = xs[i].astype(np.float32); raws[f"y_{int(sel[k]['index']):05d}"] = ys[i].astype(np.float32)
                if tails is not None and not dead[i]:
                    raws[f"tail_{int(sel[k]['index']):05d}"] = tails[i].astype(np.float32)
            print(f"  {min(lo + 500, len(sel))}/{len(sel)} [{time.time() - t0:.0f} s]", flush=True)
    else:
        cfg_m = dict(snap["config"])
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_triangle, initargs=(cfg_m,)) as ex:
            jobs = [(cfg_m, float(r["a"]), float(r["c"]), z[f"end_{int(r['index']):05d}"], tail) for r in sel]
            for k, (row, xs, ys, tl) in enumerate(ex.map(_job_sections_loop, jobs, chunksize=2)):
                row["index"] = int(sel[k]["index"]); res.append(row)
                if xs is not None:
                    raws[f"x_{row['index']:05d}"] = xs; raws[f"y_{row['index']:05d}"] = ys
                if tl is not None:
                    raws[f"tail_{row['index']:05d}"] = tl
                if (k + 1) % 200 == 0 or k + 1 == len(sel):
                    print(f"  {k + 1}/{len(sel)} [{time.time() - t0:.0f} s]", flush=True)
    out.write_csv("sections.csv", res); np.savez_compressed(out.raw / "sections.npz", **raws)
    from collections import Counter
    print("kinds (Barrio's section): " + ", ".join(f"{k} {v}" for k, v in Counter(r.get("kind_y") for r in res).most_common()) + f"; done in {time.time() - t0:.0f} s", flush=True)


def csv_rows(path):
    import csv
    with open(path, newline="", encoding="utf-8") as fh:
        yield from csv.DictReader(fh)


def run_rossler_curves(cfg, out: OutputDir, workers, smoke):
    """The bifurcation curves of the plane: the target's Hopf curves of P2 and P1, its fold and its Zero-Hopf point (analytic), and, for
    every plane experiment in ``of``, the Hopf crossings of P2 and P1 read off its census."""
    res = RP.analytic_curves(c_range=tuple(cfg.get("c_range", (0.1, 12.0))), dc=float(cfg.get("dc", 0.01)))
    for of in cfg["of"]:
        rows = list(csv_rows(OUTPUTS / of / "metrics" / "plane.csv"))
        res[of] = {"hopf_P2": RP.census_crossings(rows, "P2"), "hopf_P1": RP.census_crossings(rows, "P1")}
        print(f"  {of}: census Hopf crossings P2 {len(res[of]['hopf_P2'])}, P1 {len(res[of]['hopf_P1'])}", flush=True)
    out.snapshot(cfg, {"of": cfg["of"]}); out.write_json("curves.json", res)
    print(f"analytic: Hopf P2 {len(res['hopf_P2'])} points, Hopf P1 {len(res['hopf_P1'])}, fold {len(res['fold'])}; Zero-Hopf {res['zero_hopf']}", flush=True)


# --------------------------------------------------------------------------------------------------- Lorenz, fully observed
_F = {}


def _init_full(cfg):
    if "res" not in _F:
        r = cfg["reservoir"]; res = build_symmetric(r["seed"], gain=float(cfg["input_strength"]), n=r["n"], sr=r["spectral_radius"], d_in=3, bias=r["bias"], selection=r["selection"])
        _F["res"] = res; _F["models"] = {float(rho): LF.train(res, float(rho)) for rho in cfg["samples"]}


def _job_full(spec):
    cfg, x = spec; _init_full(cfg); res = _F["res"]; t0 = time.time()
    sep = cfg.get("separatrix"); ts = int(round(float(cfg.get("transient_check_tu", 0.0)) / LF.DT))
    if cfg["method"] == "truth":
        out = LF.measure_truth(x, separatrix=sep, transient_steps=ts); me = []
    elif cfg["method"] == "gain":
        rho = float(cfg["samples"][0]); W, fit, S, T = _F["models"][rho]; loop = LF.single_loop(res, W, S, T)
        out = LF.measure_gain(loop, x, separatrix=sep, transient_steps=ts); me = res.moving_eigs(x * W)
    else:
        rA, rB = (float(v) for v in cfg["samples"]); WA, _, SA, TA = _F["models"][rA]; WB, _, SB, TB = _F["models"][rB]; T = np.vstack([TA, TB]); S = np.vstack([SA, SB])
        out = LF.measure_line(res, WA, WB, rA, rB, x, S[LF.even_rows(S.shape[0])], max(LF.reach_of(TA), LF.reach_of(TB)), T, separatrix=sep, transient_steps=ts); s_ = (x - rA) / (rB - rA)
        me = res.moving_eigs((1.0 - s_) * WA + s_ * WB)
    row, sec, tail, tsec = LF.point_row(out, x); row["moving_eigs"] = [complex(v) for v in me]; row["seconds"] = round(time.time() - t0, 1)
    row["separatrix"] = [dict(r, x=float(x)) for r in out.get("separatrix", [])]
    return row, np.asarray(sec, np.float32), (None if tail is None else np.asarray(tail[::2], np.float32)), np.asarray(tsec, np.float32)


PAIR_JUDGED = 0.05        # the pair born where the origin loses stability is judged where it first reaches this fraction of the reach,
MIRROR_TOL = 0.05         # and is a mirror pair when one member's mirror image (-x, -y, z) lies within this fraction of the pair's size of the other


def follow_pair(rows, k, pair):
    """Follow the two new fixed points of :func:`origin_losses` up the sweep from row ``k`` -- each to the unsaturated fixed point other
    than the origin on its side of x = 0 nearest to where it was -- to the first row where the larger reaches PAIR_JUDGED of the reach
    (just past the loss the pair is small, and a model's fixed small breach of x -> -x looks large beside it), or to the last row it can
    be followed to. Returns that row's x and the pair there."""
    at = rows[k]["x"]
    for j in range(k, len(rows)):
        if j > k:
            nxt = []
            for p in pair:
                c = [np.asarray(q["readout"], float) for q in rows[j]["fixed_points"]
                     if q["class"] != "origin" and q["saturation"] < 0.5 and np.sign(q["readout"][0]) == np.sign(p[0])]
                if not c:
                    return at, pair
                nxt.append(min(c, key=lambda v: float(np.max(np.abs(v - p)))))
            pair, at = nxt, rows[j]["x"]
        if max(float(np.max(np.abs(p))) for p in pair) >= PAIR_JUDGED * float(rows[j]["reach"]):
            break
    return at, pair


def origin_losses(rows, lead):
    """Every grid interval, scanning upward, over which the origin loses stability (its leading multiplier's modulus through 1), and
    how: the leading multiplier at the upper point (real positive, real negative or complex), the interpolated crossing, and the new
    fixed points next to the origin -- at the upper point, the (at most two) unsaturated fixed points other than the origin that lie
    nearer to it than any fixed point other than the origin did at the lower point (distance: the largest coordinate of the
    difference of the readouts), with name, stability and readout. ``kind``: 'pitchfork' -- a real positive multiplier and two new
    fixed points on opposite sides of x = 0 that, followed up the sweep to where the pair reaches PAIR_JUDGED of the reach
    (:func:`follow_pair`; ``judged_at``), are mirror images of each other within MIRROR_TOL of the pair's size (``pair_size``, the
    largest coordinate of either; ``pair_asymmetry``, the largest coordinate of the difference between one and the other's mirror
    image over the pair's size); 'asymmetric pitchfork' -- the same, not mirror images (the model breaks x -> -x); 'real, one-sided'
    -- a real positive multiplier otherwise; 'flip' / 'Hopf' for a real negative / complex one."""
    def others(r, origin):
        o = np.asarray(origin["readout"], float)
        return sorted(((float(np.max(np.abs(np.asarray(q["readout"], float) - o))), i, q) for i, q in enumerate(r["fixed_points"])
                       if q is not origin and q["class"] != "origin" and q["saturation"] < 0.5), key=lambda v: v[:2])
    out = []
    for i, (r0, r1) in enumerate(zip(rows[:-1], rows[1:])):
        f0, f1 = lead(r0, "origin"), lead(r1, "origin")
        if not (f0 and f1 and f0["mods"][0] < 1.0 <= f1["mods"][0]):
            continue
        re, im = f1["mu1"]; m0, m1 = f0["mods"][0], f1["mods"][0]
        mult = "complex" if abs(im) > 1e-9 else ("real positive" if re > 0 else "real negative")
        before = others(r0, f0); d0 = before[0][0] if before else np.inf
        new = [q for d, _, q in others(r1, f1) if d < d0][:2]
        sides = sorted(float(np.sign(q["readout"][0])) for q in new)
        judged = {}
        if mult == "complex":
            kind = "Hopf"
        elif mult == "real negative":
            kind = "flip"
        elif len(new) == 2 and sides == [-1.0, 1.0]:
            at, (a, b) = follow_pair(rows, i + 1, [np.asarray(q["readout"], float) for q in new])
            size = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
            asym = float(np.max(np.abs(a - np.array([-b[0], -b[1], b[2]])))) / size
            kind = "pitchfork" if asym < MIRROR_TOL else "asymmetric pitchfork"
            judged = {"judged_at": at, "pair_size": round(size, 4), "pair_asymmetry": round(asym, 4)}
        else:
            kind = "real, one-sided"
        out.append({"between": [r0["x"], r1["x"]], "x": round(r0["x"] + (1.0 - m0) * (r1["x"] - r0["x"]) / (m1 - m0), 4), "multiplier": mult, "kind": kind, **judged,
                    "new_fixed_points": [{"class": q["class"], "stable": q["stable"], "readout": [round(v, 4) for v in q["readout"]]} for q in new]})
    return out


def runs_of(xs):
    """Consecutive grid points (the grid's own spacing) as [first, last] runs."""
    if not xs:
        return []
    step = min((b - a for a, b in zip(xs[:-1], xs[1:])), default=0.0); out = [[xs[0], xs[0]]]
    for a, b in zip(xs[:-1], xs[1:]):
        if b - a > 1.5 * step:
            out.append([b, b])
        else:
            out[-1][1] = b
    return out


def full_events(rows, method):
    """The events along the sweep, read off the census and the labels: where the origin is stable and where it loses stability (its
    leading multiplier through 1; how, :func:`origin_losses` -- the pitchfork), where the mirror pair C+- appears and where its complex
    pair crosses the unit circle (Hopf), and where the rank-1 label first becomes chaotic and first leaves the target (diverged /
    saturated), scanning upward; the label and, for a fixed point, the name of the rank-1 attractor at every grid point."""
    ev = {}

    def lead(r, cls):
        f = [q for q in r["fixed_points"] if q["class"] == cls and q["saturation"] < 0.5]
        return f[0] if f else None
    o = [(r["x"], lead(r, "origin")) for r in rows]; o = [(x, f["mods"][0]) for x, f in o if f]
    ev["origin_unstable"] = next((x1 for (x0, m0), (x1, m1) in zip(o[:-1], o[1:]) if m0 < 1.0 <= m1), None)
    ev["origin_stable"] = runs_of([x for x, m in o if m < 1.0])
    ev["origin_losses"] = origin_losses(rows, lead)
    pf = next((d for d in ev["origin_losses"] if d["kind"] in ("pitchfork", "asymmetric pitchfork")), None)
    ev["pitchfork"] = pf["x"] if pf else None; ev["pitchfork_asymmetry"] = pf["pair_asymmetry"] if pf else None
    ev["mirror_pair_from"] = next((r["x"] for r in rows if lead(r, "mirror pair")), None)

    def member(r, sign):                                   # C+ (readout x > 0) or C- (x < 0) of the mirror pair, tracked separately
        f = [q for q in r["fixed_points"] if q["class"] == "mirror pair" and q["saturation"] < 0.5 and q["pair_mod"] is not None and sign * q["readout"][0] > 0]
        return min(f, key=lambda q: float(np.linalg.norm(q["readout"]))) if f else None     # the nearest to the origin (not a far, spurious one)
    for name, sign in (("C+", 1.0), ("C-", -1.0)):
        h = [(r["x"], member(r, sign)) for r in rows]; h = [(x, f["pair_mod"]) for x, f in h if f]
        ev[f"hopf_{name}"] = [round(x0 + (1.0 - m0) * (x1 - x0) / (m1 - m0), 4) for (x0, m0), (x1, m1) in zip(h[:-1], h[1:]) if (m0 - 1.0) * (m1 - 1.0) < 0]
    ev["hopf"] = sorted(ev["hopf_C+"] + ev["hopf_C-"])
    ev["chaos_from"] = next((r["x"] for r in rows if r["label"] == "chaotic"), None)
    ev["leaves_from"] = next((r["x"] for r in rows if r["label"] in ("diverged", "saturated") and r["x"] > (ev["chaos_from"] if ev["chaos_from"] is not None else -1e9)), None)
    # between which grid points the origin's unstable branch starts to be captured on the other side: read within each stretch of the
    # separatrix method's domain (the model's own C+- both stable), never across a grid point outside it, so that a pair that is stable
    # again above the chaos is not compared with the pair below it
    flips, last = [], None                                   # last: (x, side) of the latest captured branch in the current stretch
    for r in rows:
        b = {q["branch"]: q for q in r.get("separatrix", [])}.get("+")
        if b is None or not b.get("applies"):
            last = None
            continue
        side = b.get("captured_same_side")
        if side not in ("same", "opposite"):                # in the domain but not captured (a long transient, or the bistable window)
            continue
        if last is not None and last[1] != side:
            flips.append([last[0], r["x"]])
        last = (r["x"], side)
    ev["homoclinic"] = flips
    ev["transient_chaos"] = [[r["x"], r.get("transient_lifetime_median"), r.get("transient_lifetime_max")] for r in rows if r.get("transient_chaos")]
    ev["labels"] = [[r["x"], r["label"]] for r in rows]
    ev["fixed_point_class"] = [[r["x"], r["fixed_point_class"]] for r in rows if r["label"] == "fixed point"]
    return ev


def run_lorenz_full(cfg, out: OutputDir, workers, smoke):
    """Lorenz fully observed along one axis: ``method`` line (the two samples' models mixed along rho), gain (the first sample's model at
    feedback gain eps) or truth (the target along rho); every point read by the one procedure. Writes points.csv, fixed_points.csv,
    maxima.csv (z maxima of the rank-1 attractor), root_locus.csv, events.json, separatrix.csv; for the line and the gain spectrum.csv (the
    reservoir's eigenvalues, flagged where the closed loop moves them; for the random input layer, which moves them all, the closed
    loop's eigenvalues at each sample's model, flagged outside the disc of A_0 -- root_locus.csv then holds, at every point, the
    eigenvalues outside that disc, and events.json their fewest and most) and records.csv (the records of the samples, the warm-up rows
    flagged); raw/tails.npz."""
    g = cfg["grid"]; xs = np.round(np.arange(g["lo"], g["hi"] + 1e-9, g["step"]), 6)
    if smoke:
        xs = xs[:: max(1, len(xs) // 10)][:10]
    _init_full(cfg); res = _F["res"]
    checks = {f"{rho:g}": {"fit": _F["models"][rho][1], "reach": LF.reach_of(_F["models"][rho][3])} for rho in _F["models"]}
    out.snapshot(cfg, {"lambda1_gate": LF.LAMBDA1_GATE, "windows": LF.WINDOWS.__dict__, "record": LF.RECORD, "starts": LF.STARTS, "dt": LF.DT, "checks": checks, "reservoir": res.cfg,
                       "transient_steps": int(round(float(cfg.get("transient_check_tu", 0.0)) / LF.DT)), "n_points": len(xs), "workers": workers, "smoke": smoke})
    print(f"Lorenz, full observation, {cfg['method']}: {len(xs)} points ({xs[0]:g}..{xs[-1]:g}), samples {cfg['samples']}, input strength {cfg['input_strength']}, fits {checks}", flush=True)
    t0 = time.time(); rows, secs, tails, tsecs = [], {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_full, initargs=(cfg,)) as ex:
        for k, (row, sec, tail, tsec) in enumerate(ex.map(_job_full, [(cfg, float(x)) for x in xs], chunksize=1)):
            rows.append(row); secs[f"sec_{k:05d}"] = sec; tsecs[k] = tsec
            if tail is not None:
                tails[f"tail_{k:05d}"] = tail
    ev = full_events(rows, cfg["method"]); ev["seconds"] = round(time.time() - t0, 1)
    if cfg["method"] != "truth" and res.cfg.get("selection") == "random":   # how many eigenvalues training puts outside the disc of A_0
        n_moved = [len(r["moving_eigs"]) for r in rows]; ev["moved_count"] = [min(n_moved), max(n_moved)]
    out.write_csv("points.csv", [{k: v for k, v in r.items() if k not in ("fixed_points", "moving_eigs", "separatrix")} for r in rows])
    out.write_csv("fixed_points.csv", [{"x": r["x"], "class": f["class"], "stable": f["stable"], "saturation": f["saturation"], "readout": f["readout"], "mod1": f["mods"][0],
                                        "mod2": f["mods"][1] if len(f["mods"]) > 1 else None, "mod3": f["mods"][2] if len(f["mods"]) > 2 else None, "pair_mod": f["pair_mod"],
                                        "mu1_re": f["mu1"][0], "mu1_im": f["mu1"][1]} for r in rows for f in r["fixed_points"]])
    out.write_csv("maxima.csv", [{"x": r["x"], "label": r["label"], "source": "rank1", "values": np.asarray(secs[f"sec_{k:05d}"], float)} for k, r in enumerate(rows)]
                  + [{"x": r["x"], "label": "transient chaos", "source": "transient", "values": np.asarray(tsecs[k], float)} for k, r in enumerate(rows) if tsecs[k].size])
    out.write_csv("root_locus.csv", [{"x": r["x"], "k": j, "re": v.real, "im": v.imag} for r in rows for j, v in enumerate(r["moving_eigs"])])
    out.write_json("events.json", ev); np.savez_compressed(out.raw / "tails.npz", x=xs, **tails)
    out.write_csv("separatrix.csv", [b for r in rows for b in r.get("separatrix", [])])
    if cfg["method"] != "truth" and res.cfg.get("selection") == "random":   # no eigenvalue of A stays put: the closed loop's whole spectrum at each sample's model
        disc = float(np.max(np.abs(res.lam0))) * (1.0 + 1e-6)
        out.write_csv("spectrum.csv", [{"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(abs(v) > disc), "model": f"{rho:g}"}
                                       for rho in cfg["samples"] for v in np.linalg.eigvals(res.a + res.w_in @ _F["models"][float(rho)][0])])
    elif cfg["method"] != "truth":                      # the reservoir's spectrum (flagged where the closed loop moves it)
        a_eigs = np.linalg.eigvals(res.a); r_eigs = np.linalg.eigvals(res.r)
        out.write_csv("spectrum.csv", [{"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(np.min(np.abs(r_eigs - v)) < 1e-8)} for v in a_eigs])
    if cfg["method"] != "truth":                        # the records the models were trained on
        out.write_csv("records.csv", [{"rho": float(rho), "start": k, "step": i, "warm": i < LF.RECORD["warm"], "x": float(u[i, 0]), "y": float(u[i, 1]), "z": float(u[i, 2])}
                                      for rho in cfg["samples"] for k, u in enumerate(LF.records(float(rho))) for i in range(u.shape[0])])
    from collections import Counter
    print("labels: " + ", ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in rows).most_common()), flush=True)
    print(f"origin stable on {ev['origin_stable']}; loses stability: " + "; ".join(f"{d['between']} {d['kind']} ({d['multiplier']}, {len(d['new_fixed_points'])} new next to it"
                                                                                     + (f"; the pair at {d['judged_at']}: size {d['pair_size']}, asymmetry {d['pair_asymmetry']}" if "judged_at" in d else "") + ")" for d in ev["origin_losses"]), flush=True)
    print(f"events: origin unstable {ev['origin_unstable']}, pitchfork {ev['pitchfork']}, C+- from {ev['mirror_pair_from']}, homoclinic {ev['homoclinic']}, Hopf {ev['hopf']}, chaos from {ev['chaos_from']}, leaves from {ev['leaves_from']}; {ev['seconds']} s", flush=True)
    print(f"transient chaos [x, median, max lifetime (tu)]: {ev['transient_chaos']}", flush=True)
    return ev, checks


def first_above(xs, x0):
    """The first of the crossings ``xs`` above ``x0`` (the samples' end of the sweep), or None."""
    return next((x for x in sorted(xs) if x > x0), None)


def run_lorenz_full_seeds(cfg, out: OutputDir, workers, smoke):
    """Fig. 1 over reservoir seeds: A_0 changes, and with it the eigenvectors that make W_in; nothing else. For every seed, the line and
    the gain of Fig. 1 -- the configs named by ``line`` and ``gain``, run by the same code (run_lorenz_full) on this config's grids, which
    are subsets of Fig. 1's -- each laid out as a Fig. 1 run in outputs/<group>_seed/s<kk>/<run>/ (<run> = the name of the config: line,
    gain; line_random, gain_random for the control; not committed; the seed's figure: scripts/plot_lorenz_full.py --line
    <group>_seed/s<kk>/line --gain <group>_seed/s<kk>/gain). Writes seeds.csv (the events of every seed and method), seeds.json (the
    same with the label of every grid point) and summary.json (each event over the seeds)."""
    seeds = list(range(cfg["seeds"][0], cfg["seeds"][1] + 1))
    if smoke:
        seeds = seeds[:2]
    cdir = Path(__file__).resolve().parents[1] / "configs"
    subs = {m: dict(load_config(cdir / f"{cfg[m]}.json"), grid=cfg["grids"][m], _path=cfg.get("_path")) for m in ("line", "gain")}
    truth = json.load(open(OUTPUTS / cfg["truth"] / "metrics" / "events.json", encoding="utf-8"))
    out.snapshot(cfg, {"methods": {m: {k: v for k, v in s.items() if not k.startswith("_")} for m, s in subs.items()}, "seeds": seeds, "workers": workers, "smoke": smoke})
    print(f"Fig. 1 over seeds {seeds[0]}-{seeds[-1]}: line {subs['line']['grid']}, gain {subs['gain']['grid']}, {workers} workers", flush=True)
    t0 = time.time(); res_rows = []
    for s in seeds:
        for m, sub in subs.items():
            c = dict(sub, reservoir=dict(sub["reservoir"], seed=int(s)), experiment=f"{Path(out.name).parent}/s{s:02d}/{Path(cfg[m]).name}")
            _F.clear()                                      # the main process's reservoir and models are those of the previous seed
            ev, checks = run_lorenz_full(c, OutputDir(c["experiment"]), workers, smoke)
            top = 1.0 if m == "gain" else max(float(v) for v in c["samples"])      # where the samples sit: eps = 1 on the gain axis
            res_rows.append({"seed": int(s), "method": m, "fits": checks, "events": ev, "hopf_C+_above": first_above(ev["hopf_C+"], top),
                             "hopf_C-_above": first_above(ev["hopf_C-"], top)})
            print(f"== seed {s:2d} {m}: origin stable {ev['origin_stable']}, loses stability {[(d['between'], d['kind'], d.get('pair_asymmetry')) for d in ev['origin_losses']]}, homoclinic {ev['homoclinic'][:2]}, Hopf C+ {ev['hopf_C+']} C- {ev['hopf_C-']}, chaos from {ev['chaos_from']}, "
                  f"leaves from {ev['leaves_from']}, transient chaos at {[t[0] for t in ev['transient_chaos']]}", flush=True)
    out.write_json("seeds.json", {"seeds": seeds, "truth_line": {k: truth.get(k) for k in ("origin_unstable", "homoclinic", "hopf", "chaos_from", "transient_chaos")}, "rows": res_rows})

    def count(ev, lab):
        return sum(1 for _, q in ev["labels"] if q == lab)
    out.write_csv("seeds.csv", [{"seed": r["seed"], "method": r["method"], "fit_max": max(v["fit"] for v in r["fits"].values()), "origin_unstable": r["events"]["origin_unstable"],
                                 "origin_stable": np.asarray(r["events"]["origin_stable"], float).ravel(), "origin_loss_kinds": "|".join(d["kind"] for d in r["events"]["origin_losses"]),
                                 "pitchfork": r["events"]["pitchfork"], "pitchfork_asymmetry": r["events"]["pitchfork_asymmetry"], "mirror_pair_from": r["events"]["mirror_pair_from"], "homoclinic": np.asarray(r["events"]["homoclinic"][0] if r["events"]["homoclinic"] else [], float),
                                 "n_homoclinic_flips": len(r["events"]["homoclinic"]), "hopf_C+": np.asarray(r["events"]["hopf_C+"], float), "hopf_C-": np.asarray(r["events"]["hopf_C-"], float),
                                 "hopf_C+_above": r["hopf_C+_above"], "hopf_C-_above": r["hopf_C-_above"], "chaos_from": r["events"]["chaos_from"], "leaves_from": r["events"]["leaves_from"],
                                 "transient_chaos": np.asarray([t[0] for t in r["events"]["transient_chaos"]], float), "n_chaotic": count(r["events"], "chaotic"),
                                 "n_diverged": count(r["events"], "diverged"), "n_saturated": count(r["events"], "saturated"), "n_unresolved": count(r["events"], "unresolved"),
                                 **({"moved_count": np.asarray(r["events"]["moved_count"], float)} if "moved_count" in r["events"] else {}), "seconds": r["events"]["seconds"]} for r in res_rows])
    summ = {"seeds": seeds, "seconds": round(time.time() - t0, 1)}
    for m in subs:
        rr = [r for r in res_rows if r["method"] == m]; summ[m] = {}
        summ[m]["origin_never_stable"] = sum(1 for r in rr if not r["events"]["origin_stable"])
        summ[m]["first_origin_loss_kind"] = {r["seed"]: (r["events"]["origin_losses"][0]["kind"] if r["events"]["origin_losses"] else None) for r in rr}
        for key, get in (("origin_unstable", lambda r: r["events"]["origin_unstable"]), ("pitchfork", lambda r: r["events"]["pitchfork"]), ("pitchfork_asymmetry", lambda r: r["events"]["pitchfork_asymmetry"]), ("homoclinic_first_flip", lambda r: r["events"]["homoclinic"][0][1] if r["events"]["homoclinic"] else None),
                         ("hopf_C+_above", lambda r: r["hopf_C+_above"]), ("hopf_C-_above", lambda r: r["hopf_C-_above"]), ("chaos_from", lambda r: r["events"]["chaos_from"]),
                         ("leaves_from", lambda r: r["events"]["leaves_from"])):
            v = {r["seed"]: get(r) for r in rr}; f = [x for x in v.values() if x is not None]
            summ[m][key] = {"found": len(f), "of": len(rr), "median": float(np.median(f)) if f else None, "min": min(f) if f else None, "max": max(f) if f else None, "by_seed": v}
        print(f"== {m}: origin never stable {summ[m]['origin_never_stable']}/{len(rr)}; " + "; ".join(f"{k} {d['found']}/{d['of']} median {d['median']} [{d['min']}, {d['max']}]"
              for k, d in summ[m].items() if isinstance(d, dict) and "found" in d), flush=True)
    out.write_json("summary.json", summ)
    print(f"done in {summ['seconds']} s", flush=True)


def _job_fixed_points(spec):
    cfg, a, cs = spec; _init_triangle(cfg); t0 = time.time()
    rows, fold = RP.track_fixed_points(_T["tri"], a, cs); return rows, fold, round(time.time() - t0, 1)


def run_rossler_fixed_points(cfg, out: OutputDir, workers, smoke):
    """The mixture's own fixed points on a window (``grid``), tracked column by column downwards in c (continuation), for the RC's own
    Hopf curve, fold and Zero-Hopf point -- the census of the plane runs names fixed points by the target's equilibria and so records
    nothing below the target's fold. Writes fixed_points.csv (one row per fixed point and grid point), events.csv / events.json (per
    column: the Hopf points of the inner fixed point, the fold refined by bisection, the lowest c with a fixed point; and where Hopf and
    fold meet)."""
    ga, gc = cfg["grid"]["a"], cfg["grid"]["c"]
    a_vals = [round(float(a), 6) for a in np.arange(ga[0], ga[1] + 1e-9, ga[2])]; c_vals = [round(float(c), 6) for c in np.arange(gc[0], gc[1] + 1e-9, gc[2])]
    if smoke:
        a_vals = a_vals[:: max(1, len(a_vals) // 4)][:4]; c_vals = c_vals[:: max(1, len(c_vals) // 12)]
    _init_triangle(cfg)
    out.snapshot(cfg, {"vertices": _T["tri"].vertex_rows, "reach": _T["tri"].reach, "n_columns": len(a_vals), "n_c": len(c_vals), "workers": workers, "smoke": smoke})
    print(f"Rossler fixed points (mixture): {len(a_vals)} columns x {len(c_vals)} values of c, {workers} workers", flush=True); t0 = time.time(); rows, events = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_triangle, initargs=(cfg,)) as ex:
        for a, (rr, fold, sec) in zip(a_vals, ex.map(_job_fixed_points, [(cfg, a, c_vals) for a in a_vals])):
            rows += rr; ev = RP.column_events(rr, c_vals, fold); ev["seconds"] = sec; events.append(ev)
            print(f"  a={a:.3f}: Hopf {ev['hopf']}, fold {ev['fold']}{'' if fold is None else ' (inner |pair| there ' + format(fold['inner_pair_mod'], '.4f') + ')'}, "
                  f"lowest c with a fixed point {ev['lowest_c']} ({ev['n_at_lowest']} there) [{sec} s]", flush=True)
    zh, how = RP.zero_hopf_of(events)
    out.write_csv("fixed_points.csv", rows); out.write_csv("events.csv", events)
    out.write_json("events.json", {"columns": events, "zero_hopf": zh, "zero_hopf_how": how, "grid": cfg["grid"], "seconds": round(time.time() - t0, 1)})
    print(f"== Zero-Hopf point of the mixture (Hopf meets fold): {zh} ({how}); {len(rows)} fixed points; done in {time.time() - t0:.0f} s")


KINDS = {"pair": run_pair, "seeds": run_seeds, "models": run_models, "pairs": run_pairs, "rossler_models": run_rossler_models, 
         "rossler_plane": run_rossler_plane, "rossler_sections": run_rossler_sections, "rossler_curves": run_rossler_curves, "rossler_fixed_points": run_rossler_fixed_points, "lorenz_full": run_lorenz_full,
         "lorenz_full_seeds": run_lorenz_full_seeds}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None, help="override the reservoir seed (output: inspect/<group>/<run>_s<kk>; for inspecting one seed of a seed study)")
    ap.add_argument("--strength", type=float, default=None, help="override the input strength (output: inspect/<group>/<run>_g<strength>; for choosing it)"); args = ap.parse_args()
    cfg = load_config(args.config); name = cfg["experiment"]; workers = args.workers or int(cfg.get("workers", 1))
    if args.seed is not None:
        cfg["reservoir"] = dict(cfg["reservoir"], seed=int(args.seed)); name += f"_s{args.seed:02d}"
    if args.strength is not None:
        cfg["input_strength"] = float(args.strength); name += f"_g{args.strength:g}"
    name = ("smoke/" if args.smoke else "inspect/" if (args.seed is not None or args.strength is not None) else "") + name
    out = OutputDir(name); print(f"experiment {name} ({cfg['kind']}) -> {out.root}", flush=True)
    KINDS[cfg["kind"]](cfg, out, max(1, workers), args.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
