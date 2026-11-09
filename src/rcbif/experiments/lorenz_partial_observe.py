"""Fig. 3 -- the Lorenz system observed through x (configs/lorenz_partial_observe*): the kinds

* ``pair``  -- the two single models at the samples (rho_A, rho_B), then their mixture swept along rho(s) with every detail the
  bifurcation figure draws (labels, exponents, invariant-set maxima, fixed points, root locus, the target);
* ``seeds`` -- the pair over many reservoir seeds (A_0 and the direction of W_in change, nothing else): the route of every seed and
  its class, each seed also laid out as a pair run in outputs/<group>/s<kk>/ (not committed).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rcbif import line, routes, single
from rcbif import lorenz_x as L
from rcbif.io import OutputDir
from rcbif.preshape import build_preshaped
from rcbif.windows import Windows


# ------------------------------------------------------------------------------------------------------------ the pieces
def reservoir_from(cfg, seed=None):
    r = cfg["reservoir"]
    return build_preshaped(
        r["seed"] if seed is None else seed,
        gain=r["gain"],
        n=r["n"],
        sr=r["spectral_radius"],
        theta=np.pi * r["theta_over_pi"],
        d_in=1,
        bias=r["bias"],
        rule=r["rule"],
    )


def records_from(cfg):
    rec = dict(single.RECORDS)
    rec.update(cfg.get("records", {}))
    return rec


def grid_from(cfg):
    g = cfg["grid"]
    return np.round(np.arange(g["lo"], g["hi"] + 1e-9, g["step"]), 6)


def transient_steps_of(cfg):
    """The horizon of the long-transient test of chaotic attractors (``transient_check_tu`` in the config; 0 = off), in steps."""
    return int(round(float(cfg.get("transient_check_tu", 0.0)) / L.DT))


def _job_model(spec):
    """One single model (its own reservoir from the seed; cheap) at one rho."""
    cfg, seed, rho, gate = spec
    t0 = time.time()
    res = reservoir_from(cfg, seed)
    row, w_out, S = single.train_at(res, rho, gate, records_from(cfg), Windows.from_config(cfg["windows"]))
    row["seed"] = int(seed)
    row["seconds"] = round(time.time() - t0, 1)
    return row, w_out, S


_G = {}  # the sweep's shared inputs in each worker process


def _init_point(G):
    _G.update(G)


def _job_point(rho):
    G = _G
    return line.measure_point(
        G["res"],
        G["WA"],
        G["WB"],
        G["rA"],
        G["rB"],
        float(rho),
        G["starts"],
        G["reach"],
        G["gate"],
        G["windows"],
        truth_shapes=G["truth"],
        detail=G["detail"],
        truth_lyap=abs(rho / G["truth_step"] - round(rho / G["truth_step"])) < 1e-9,
        truth_tu=G["truth_tu"],
        listen_steps=G["listen"],
        transient_steps=G.get("transient_steps", 0),
        detail_truth=G.get("detail_truth", True),
    )


def sweep_one(
    res,
    W,
    rA,
    rB,
    rec,
    windows,
    gate,
    truth,
    grid,
    detail,
    truth_step,
    truth_tu,
    workers,
    stop,
    transient_steps=0,
    detail_truth=True,
):
    """The mixture of the two models W[rA], W[rB] swept over ``grid``; ``workers`` > 1 measures the grid points in parallel."""
    starts = line.training_starts(W["states"][rA], W["states"][rB])
    reach = max(W["reach"][rA], W["reach"][rB])
    G = dict(
        res=res,
        WA=W[rA],
        WB=W[rB],
        rA=rA,
        rB=rB,
        starts=starts,
        reach=reach,
        gate=gate,
        windows=windows,
        truth=truth,
        detail=detail,
        truth_step=truth_step,
        truth_tu=truth_tu,
        listen=rec["warm_attractor"],
        transient_steps=transient_steps,
        detail_truth=detail_truth,
    )
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_point, initargs=(G,)) as ex:
            return line.sweep_pair(grid, rA, rB, _job_point, mapper=ex.map, batch=workers, stop=stop)
    _init_point(G)
    return line.sweep_pair(grid, rA, rB, _job_point, stop=stop)


def _job_truth(spec):
    """The target at one grid point (seed-independent: the seed study computes it once for all seeds)."""
    rho, lyap, total_tu = spec
    return line.truth_at(float(rho), lyap=bool(lyap), total_tu=float(total_tu))


def readout_summary(info):
    """The columns of a table that say what the least-squares solve kept (:func:`rcbif.readout.fit_readout`)."""
    info = info or {}
    return {f"readout_{k}": info.get(k) for k in ("rows", "rcond", "rank", "kept_min", "dropped_max", "w_out_max_abs")}


# ------------------------------------------------------------------------------------------------------------ the tables
def model_summary(r):
    """One single model as a row of single_models.csv: the checks, the reproduction verdict, the exponents and M = W_out Q."""
    keys = (
        "rho",
        "seed",
        "regime",
        "success",
        "fit",
        "label",
        "vpt_in_sample_LT",
        "vpt_mean_LT",
        "vpt_min_LT",
        "tent_distance",
        "tent_coverage",
        "loop_sign_changes",
        "truth_sign_changes",
        "end_agree",
        "n_settled",
        "t_valid_median_tu",
        "W_out_norm",
        "M_norm",
        "seconds",
    )
    out = {k: r.get(k) for k in keys}
    if r.get("loop_absx_range") is not None:
        out["loop_absx_max"] = r["loop_absx_range"][1]
    if r.get("truth_absx_range") is not None:
        out["truth_absx_max"] = r["truth_absx_range"][1]
    for j in range(3):
        out[f"loop_le{j + 1}"] = r["loop_ls"][j]
        out[f"truth_le{j + 1}"] = r["truth_ls"][j]
        out[f"M{j + 1}"] = r["M"][0][j]
    for eq in ("C+", "C-"):
        mm = r["multiplier_match"].get(eq) or {}
        out[f"{eq}_pair_mod"] = (mm.get("pair") or [None])[0]
        out[f"{eq}_stable"] = mm.get("stable")
    out.update(readout_summary(r.get("readout")))
    return out


def write_sweep_tables(out: OutputDir, rows, rA, rB):
    """The tables of a swept line: points.csv, attractors.csv, fixed_points.csv, root_locus.csv and, when the rows carry the detail
    of the figures, maxima.csv (the |x| maxima of the rank-1 and rank-2 attractors and the target's) and truth.csv."""
    pts, atts, fps, locus, maxima, truth = [], [], [], [], [], []
    for r in rows:
        rho = r["rho"]
        pts.append(
            {
                "rho": rho,
                "s": r["s"],
                "label": r["label"],
                "n_starts": r["n_starts"],
                "n_diverged": r["n_diverged"],
                "n_saturated": r["n_saturated"],
                "n_attractors": r["n_attractors"],
            }
        )
        for k, a in enumerate(r["attractors"]):
            atts.append(
                {
                    "rho": rho,
                    "s": r["s"],
                    "rank": a["rank"],
                    "label": a["label"],
                    "le1": a["lambda1"],
                    "le2": a["lambda2"],
                    "le3": a["lambda3"],
                    "period": a["period"],
                    "n_orbits": a["n_orbits"],
                    "started_from": a["started_from"],
                    "n_extensions": a["n_extensions"],
                    "fixed_point_class": a["fixed_point_class"],
                    "amplitude": a["amplitude"],
                }
            )
            if "xmax" in r and k < len(r["xmax"]):
                maxima.append(
                    {
                        "rho": rho,
                        "source": f"rank{k + 1}",
                        "label": a["label"],
                        "values": np.asarray(r["xmax"][k], float),
                    }
                )
        for f in r["fixed_points"]:
            fps.append(
                {
                    "rho": rho,
                    "x": f["x"],
                    "eq": f["eq"],
                    "stable": f["stable"],
                    "saturation": f["saturation"],
                    "pair_mod": (f["pair"] or [None, None])[0],
                    "pair_arg": (f["pair"] or [None, None])[1],
                    "mod1": f["mods"][0],
                    "mod2": f["mods"][1],
                    "mod3": f["mods"][2],
                }
            )
        for k, (re, im) in enumerate(r["moving_eigs"]):
            locus.append({"rho": rho, "s": r["s"], "k": k, "re": re, "im": im})
        if "truth" in r:
            tr = r["truth"]
            les_t = tr["les"] if tr["les"] is not None else [float("nan")] * 3
            truth.append(
                {
                    "rho": rho,
                    "kind": tr["kind"],
                    "le1": les_t[0],
                    "le2": les_t[1],
                    "le3": les_t[2],
                    "n_xmax": int(np.size(tr["xmax"])),
                }
            )
            maxima.append({"rho": rho, "source": "truth", "label": tr["kind"], "values": np.asarray(tr["xmax"], float)})
    out.write_csv("points.csv", pts)
    out.write_csv("attractors.csv", atts)
    out.write_csv("fixed_points.csv", fps)
    out.write_csv("root_locus.csv", locus)
    if maxima:
        out.write_csv("maxima.csv", maxima)
        out.write_csv("truth.csv", truth)


def spectrum_rows(res):
    """The reservoir's eigenvalues, flagged where the closed loop moves them (the three of the root locus)."""
    a_eigs = np.linalg.eigvals(res.a)
    r_eigs = np.linalg.eigvals(res.r)
    return [
        {"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(np.min(np.abs(r_eigs - v)) < 1e-8)}
        for v in a_eigs
    ]


def save_orbits(path, rows):
    """raw/sweep.npz: the representative tails of the rank-1 and rank-2 attractors and the target's x at every grid point."""
    np.savez_compressed(
        path,
        rhos=np.array([r["rho"] for r in rows]),
        **{f"tail_{i}_{k}": t for i, r in enumerate(rows) for k, t in enumerate(r["tails"])},
        **{f"truth_x_{i}": r["truth"]["x"] for i, r in enumerate(rows)},
    )


# ------------------------------------------------------------------------------------------------------------- pair
def run_pair(cfg, out: OutputDir, workers, smoke):
    rA, rB = (float(v) for v in cfg["pair"])
    rec = records_from(cfg)
    windows = Windows.from_config(cfg["windows"])
    grid = grid_from(cfg)
    if smoke:
        grid = np.round(np.arange(rA - 2.0, rB + 1.0 + 1e-9, 1.0), 6)
        rec["truth_tu"] = 100.0
    gate = L.lambda1_gate(rec["truth_tu"])
    res = reservoir_from(cfg)
    res.save(out.raw / "net.npz")
    shape = tuple(cfg.get("shape_rhos", line.SHAPE_RHOS))
    truth = {f"{rho:g}": line.truth_shape(rho, total_tu=rec["truth_tu"]) for rho in shape}
    print(
        f"pair ({rA:g}, {rB:g}): lambda_1 gate {gate:.6f}; grid {grid.min():g}..{grid.max():g} step {np.min(np.diff(grid)):g} ({grid.size} points), {workers} workers",
        flush=True,
    )
    t0 = time.time()
    rows, W = [], {"reach": {}, "states": {}}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for row, w_out, S in ex.map(_job_model, [(cfg, res.cfg["seed"], rho, gate) for rho in (rA, rB)]):
            rows.append(row)
            W[row["rho"]] = w_out
            W["reach"][row["rho"]] = float(row["reach"])
            W["states"][row["rho"]] = S
    out.snapshot(
        cfg,
        {
            "lambda1_gate": gate,
            "reservoir": res.cfg,
            "windows": windows.__dict__,
            "records": rec,
            "grid": grid.tolist(),
            "readouts": {f"{r['rho']:g}": r["readout"] for r in rows},
            "workers": workers,
            "smoke": smoke,
        },
    )
    for r in rows:
        print(
            f"  single model at rho {r['rho']:g}: {r['regime']}, {'reproduces' if r['success'] else 'FAILS'}, label {r['label']}, readout rank {r['readout']['rank']}, {r['seconds']} s",
            flush=True,
        )
    out.write_json("single_models.json", {"rows": rows})
    out.write_csv("single_models.csv", [model_summary(r) for r in rows])
    np.savez_compressed(
        out.raw / "models.npz",
        **{f"W_out_{rho:g}": W[rho] for rho in (rA, rB)},
        **{f"states_{rho:g}": W["states"][rho] for rho in (rA, rB)},
        rhos=np.array([rA, rB]),
        Q=res.q,
        R=res.r,
        Cin=res.c_in,
    )
    sw = sweep_one(
        res,
        W,
        rA,
        rB,
        rec,
        windows,
        gate,
        truth,
        grid,
        True,
        float(cfg.get("truth_lyapunov_step", 0.5)),
        rec["truth_tu"],
        workers,
        cfg.get("stop_when_all_diverged", True),
        transient_steps_of(cfg),
    )
    ev = line.events(sw, rA, rB, shape)
    cls, flags = routes.route_class(ev, rA, rB)
    ev.update(
        route_class=cls,
        flags=flags,
        route=routes.route_string(routes.segments(ev["majority"])),
        pair=[rA, rB],
        M_A=res.M(W[rA])[0].tolist(),
        M_B=res.M(W[rB])[0].tolist(),
        R_eigenvalues=[[float(v.real), float(v.imag)] for v in np.linalg.eigvals(res.r)],
        invariant_residual=res.invariant_residual,
        seconds=round(time.time() - t0, 1),
    )
    out.write_json("events.json", ev)
    write_sweep_tables(out, sw, rA, rB)
    out.write_csv("spectrum.csv", spectrum_rows(res))
    save_orbits(out.raw / "sweep.npz", sw)
    for r in sw:
        les = [
            round(a["lambda1"], 2) if a["lambda1"] is not None and np.isfinite(a["lambda1"]) else None
            for a in r["attractors"]
        ]
        print(
            f"  rho {r['rho']:6.2f}: {r['label']:12s} attractors {[(a['rank'], a['label'], a['started_from']) for a in r['attractors']]}  LE1 {les}"
            f"  C+- {line.c_pm_of(r['fixed_points'], r['rho'])}  diverged {r['n_diverged']}/{r['n_starts']}",
            flush=True,
        )
    print(
        f"events: Hopf C+ {ev['hopf_C+']} C- {ev['hopf_C-']} | end of chaos {ev['end_of_chaos']} (chaos-free below {ev['chaos_free_below']}) | computed {ev['computed_range']} | {cls} | {ev['seconds']} s",
        flush=True,
    )


# ------------------------------------------------------------------------------------------------------------- seeds
SEED_DETAIL = (
    "xmax",
    "tails",
    "truth",
)  # the orbits and maxima a seed's figure and gif draw (stripped from routes.json)
SINGLE_KEYS = (
    "rho",
    "regime",
    "success",
    "label",
    "loop_absx_range",
    "truth_absx_range",
    "loop_ls",
    "truth_ls",
    "vpt_in_sample_LT",
    "vpt_mean_LT",
    "fit",
    "readout",
    "tent_distance",
    "tent_coverage",
    "loop_sign_changes",
    "truth_sign_changes",
    "W_out_norm",
    "M",
)  # what routes.json keeps of each single model: the quantities its verdict is made of, and the rest of its checks


def _job_seed(spec):
    """One seed of the seed study: the two single models, the sweep (with the orbits and maxima of every point, for the seed's
    figure and gif; the target is added by the caller), the events and the route."""
    cfg, seed, gate, truth, grid = spec
    t0 = time.time()
    rA, rB = (float(v) for v in cfg["pair"])
    rec = records_from(cfg)
    windows = Windows.from_config(cfg["windows"])
    res = reservoir_from(cfg, seed)
    rows, W = [], {"reach": {}, "states": {}}
    for rho in (rA, rB):
        row, w_out, S = single.train_at(res, rho, gate, rec, windows)
        rows.append(row)
        W[rho] = w_out
        W["reach"][rho] = float(row["reach"])
        W["states"][rho] = S
    sw = sweep_one(
        res,
        W,
        rA,
        rB,
        rec,
        windows,
        gate,
        truth,
        grid,
        True,
        1.0,
        rec["truth_tu"],
        1,
        cfg.get("stop_when_all_diverged", True),
        transient_steps_of(cfg),
        detail_truth=False,
    )
    ev = line.events(sw, rA, rB, tuple(cfg.get("shape_rhos", line.SHAPE_RHOS)))
    cls, flags = routes.route_class(ev, rA, rB)
    segs = routes.segments(ev["majority"])
    return {
        "seed": int(seed),
        "single": [{k: r.get(k) for k in SINGLE_KEYS} for r in rows],
        "events": ev,
        "route_class": cls,
        "flags": flags,
        "segments": segs,
        "route": routes.route_string(segs),
        "rows": sw,
        "seconds": round(time.time() - t0, 1),
        "net": {"A": res.a, "W_in": res.w_in, "b": res.b, "Q": res.q, "cfg": json.dumps(res.cfg)},
        "W_out": {f"{rho:g}": W[rho] for rho in (rA, rB)},
        "M_A": res.M(W[rA])[0].tolist(),
        "M_B": res.M(W[rB])[0].tolist(),
        "spectrum": spectrum_rows(res),
    }


def write_seed_run(base, cfg, r, truths, rA, rB, extra):
    """One seed of the seed study laid out as a pair run, in outputs/<group>/s<kk>/ (not committed): the tables and orbits that
    scripts/plot_partial_line.py and scripts/gif_partial_line.py read, with the target from the study's one computation per grid
    point. Strips the orbits from the seed's rows (routes.json keeps the readings only)."""
    o = OutputDir(f"{Path(base).parent}/s{r['seed']:02d}")
    sw = r["rows"]
    for row in sw:
        row["truth"] = truths[row["rho"]]
    o.snapshot(dict(cfg, reservoir=dict(cfg["reservoir"], seed=r["seed"])), dict(extra, of=base, seed=r["seed"]))
    o.write_json(
        "events.json",
        dict(
            r["events"],
            route_class=r["route_class"],
            flags=r["flags"],
            route=r["route"],
            pair=[rA, rB],
            M_A=r["M_A"],
            M_B=r["M_B"],
            seconds=r["seconds"],
        ),
    )
    write_sweep_tables(o, sw, rA, rB)
    o.write_csv("spectrum.csv", r["spectrum"])
    o.write_json("single_models.json", {"rows": r["single"]})
    save_orbits(o.raw / "sweep.npz", sw)
    r["rows"] = [{k: v for k, v in q.items() if k not in SEED_DETAIL} for q in sw]


def distribution(values):
    v = [x for x in values if x is not None]
    return {
        "found": len(v),
        "median": float(np.median(v)) if v else None,
        "min": min(v, default=None),
        "max": max(v, default=None),
    }


def run_seeds(cfg, out: OutputDir, workers, smoke):
    rA, rB = (float(v) for v in cfg["pair"])
    rec = records_from(cfg)
    grid = grid_from(cfg)
    seeds = list(range(cfg["seeds"][0], cfg["seeds"][1] + 1))
    if smoke:
        seeds = seeds[:2]
        grid = np.round(np.arange(rA - 2.0, rB + 1.0 + 1e-9, 1.0), 6)
        rec["truth_tu"] = 100.0
        cfg = dict(cfg, records=rec)
    gate = L.lambda1_gate(rec["truth_tu"])
    shape = tuple(cfg.get("shape_rhos", line.SHAPE_RHOS))
    truth = {f"{rho:g}": line.truth_shape(rho, total_tu=rec["truth_tu"]) for rho in shape}
    out.snapshot(
        cfg,
        {
            "lambda1_gate": gate,
            "records": rec,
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
    step = float(cfg.get("truth_lyapunov_step", 0.5))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        truths = dict(
            zip(
                [float(v) for v in grid],
                ex.map(_job_truth, [(float(v), abs(v / step - round(v / step)) < 1e-9, rec["truth_tu"]) for v in grid]),
            )
        )
        print(f"the target at {len(truths)} grid points: {time.time() - t0:.0f} s", flush=True)
        res = list(ex.map(_job_seed, [(cfg, s, gate, truth, grid) for s in seeds]))
    for r in res:
        write_seed_run(
            out.name,
            cfg,
            r,
            truths,
            rA,
            rB,
            {"lambda1_gate": gate, "records": rec, "grid": grid.tolist(), "smoke": smoke},
        )
        r.pop("M_A")
        r.pop("M_B")
        r.pop("spectrum")
        net = r.pop("net")
        W = r.pop("W_out")
        (out.raw / "seeds").mkdir(exist_ok=True)
        np.savez_compressed(out.raw / "seeds" / f"s{r['seed']}.npz", **net, **{f"W_out_{k}": v for k, v in W.items()})
        print(
            f"seed {r['seed']:2d} | single {'/'.join('OK' if s['success'] else 'bad' for s in r['single'])} | Hopf C+ {r['events']['hopf_C+']} C- {r['events']['hopf_C-']}"
            f" | end of chaos {r['events']['end_of_chaos']} | {r['route_class']} | {r['seconds']} s\n         route: {r['route']}",
            flush=True,
        )
    out.write_json("routes.json", {"pair": [rA, rB], "seeds": res})
    out.write_csv(
        "routes.csv",
        [
            {
                "seed": r["seed"],
                "single_A_ok": r["single"][0]["success"],
                "single_B_ok": r["single"][1]["success"],
                "hopf_C+": r["flags"]["hp"],
                "hopf_C-": r["flags"]["hm"],
                "chaos_down": r["flags"]["chaos_down"],
                "end_of_chaos": r["flags"]["end_of_chaos"],
                "chaos_free_below": r["flags"]["chaos_free_below"],
                "below": r["flags"]["below"],
                "band": r["flags"]["band"],
                "upper_limit": r["flags"]["upper_limit"],
                "computed_lo": (r["flags"]["computed_range"] or [None, None])[0],
                "computed_hi": (r["flags"]["computed_range"] or [None, None])[1],
                "route_class": r["route_class"],
                "route": r["route"],
                "seconds": r["seconds"],
            }
            for r in res
        ],
    )
    out.write_csv(
        "single_models.csv",
        [{"seed": r["seed"], "model": "AB"[k], **model_row(s)} for r in res for k, s in enumerate(r["single"])],
    )
    classes = {}
    for r in res:
        classes.setdefault(r["route_class"].split(":")[0], []).append(r["seed"])
    both = [r["seed"] for r in res if all(s["success"] for s in r["single"])]
    A = [r["seed"] for r in res if r["route_class"].startswith("A")]
    A_both = [s for s in A if s in both]
    summary = {
        "n_seeds": len(res),
        "classes": dict(sorted(classes.items())),
        "both_single_models_pass": both,
        "n_both_single_models_pass": len(both),
        "class_A": A,
        "rate_all": len(A) / len(res),
        "class_A_given_single_pass": A_both,
        "rate_given_single_pass": (len(A_both) / len(both)) if both else None,
        "hopf_C+": distribution(r["flags"]["hp"] for r in res),
        "hopf_C-": distribution(r["flags"]["hm"] for r in res),
        "end_of_chaos": distribution(r["flags"]["end_of_chaos"] for r in res),
        "seconds": round(time.time() - t0, 1),
    }
    out.write_json("summary.json", summary)
    print("== classes: " + "; ".join(f"{k}: {len(v)} ({', '.join(map(str, v))})" for k, v in sorted(classes.items())))
    print(
        f"== A: {len(A)}/{len(res)} of all seeds; both single models pass {len(both)}/{len(res)}, of which A {len(A_both)}; {summary['seconds']} s"
    )


def model_row(s):
    """One single model of a seed as a row of the seed study's single_models.csv: the verdict and what it is made of."""
    ls, tl = s.get("loop_ls") or [None] * 3, s.get("truth_ls") or [None] * 3
    return {
        "rho": s.get("rho"),
        "regime": s.get("regime"),
        "success": s.get("success"),
        "label": s.get("label"),
        "loop_absx_max": (s.get("loop_absx_range") or [None, None])[1],
        "truth_absx_max": (s.get("truth_absx_range") or [None, None])[1],
        **{f"loop_le{j + 1}": ls[j] for j in range(3)},
        **{f"truth_le{j + 1}": tl[j] for j in range(3)},
        "vpt_in_sample_LT": s.get("vpt_in_sample_LT"),
        "fit": s.get("fit"),
        **readout_summary(s.get("readout")),
    }


KINDS = {"pair": run_pair, "seeds": run_seeds}
