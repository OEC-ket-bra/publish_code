"""Fig. 3, the tables of a run: what a pair run and a seed study write (metrics/*.csv, raw/sweep.npz), from the rows the runner
has measured. Nothing is computed here.
"""

from __future__ import annotations

import numpy as np

from rcbif.io import OutputDir


def readout_summary(info):
    """The columns of a table that say what the least-squares solve kept (:func:`rcbif.run_reservoir.fit_readout`)."""
    info = info or {}
    return {f"readout_{k}": info.get(k) for k in ("rows", "rcond", "rank", "kept_min", "dropped_max", "w_out_max_abs")}


def model_row(r):
    """One training-point model as a row of train_point_models.csv: the verdict and what it is made of (the label, the size and
    the exponents of its closed loop against the target's, the valid prediction times), the fit and M = W_out Q."""
    keys = (
        "rho",
        "success",
        "label",
        "loop_absx_max",
        "truth_absx_max",
        "vpt_from_start_LT",
        "vpt_mean_LT",
        "vpt_min_LT",
        "fit",
        "W_out_norm",
        "M_norm",
    )
    out = {k: r[k] for k in keys}
    for j in range(3):
        out[f"loop_le{j + 1}"] = r["loop_ls"][j]
        out[f"truth_le{j + 1}"] = r["truth_ls"][j]
    for j, v in enumerate(r["M"][0]):  # M = W_out Q: three entries with anchoring, one with the random input layer
        out[f"M{j + 1}"] = v
    out.update(readout_summary(r["readout"]))
    return out


def write_sweep_tables(out: OutputDir, rows):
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


def save_orbits(path, rows):
    """raw/sweep.npz: the representative tails of the rank-1 and rank-2 attractors and the target's x at every grid point."""
    np.savez_compressed(
        path,
        rhos=np.array([r["rho"] for r in rows]),
        **{f"tail_{i}_{k}": t for i, r in enumerate(rows) for k, t in enumerate(r["tails"])},
        **{f"truth_x_{i}": r["truth"]["x"] for i, r in enumerate(rows)},
    )


SEED_DETAIL = (
    "xmax",
    "tails",
    "truth",
)  # the orbits and maxima a seed's figure and gif draw (stripped from routes.json)


MODEL_KEYS = (
    "rho",
    "success",
    "label",
    "loop_absx_max",
    "truth_absx_max",
    "loop_ls",
    "truth_ls",
    "vpt_from_start_LT",
    "vpt_mean_LT",
    "vpt_min_LT",
    "fit",
    "readout",
    "W_out_norm",
    "M_norm",
    "M",
)  # what routes.json keeps of each training-point model: the quantities its verdict is made of, and the rest of its checks


def write_seed_run(base, cfg, r, truths, rA, rB, extra):
    """One seed of the seed study laid out as a pair run, in outputs/<group>/<run>/s<kk>/ (not committed): the tables and orbits that
    scripts/plot_partial_line.py and scripts/gif_partial_line.py read, with the target from the study's one computation per grid
    point. Strips the orbits from the seed's rows (routes.json keeps the readings only)."""
    o = OutputDir(f"{base}/s{r['seed']:02d}")
    sw = r["rows"]
    for row in sw:
        row["truth"] = truths[row["rho"]]
    rc = dict(cfg["rc"], reservoir=dict(cfg["rc"]["reservoir"], seed=r["seed"]))
    o.snapshot(dict(cfg, rc=rc), dict(extra, of=base, seed=r["seed"]))
    o.write_json(
        "events.json",
        dict(
            r["events"],
            route_class=r["route_class"],
            route_description=r["route_description"],
            flags=r["flags"],
            route=r["route"],
            train_points=[rA, rB],
            M_A=r["M_A"],
            M_B=r["M_B"],
            seconds=r["seconds"],
        ),
    )
    write_sweep_tables(o, sw)
    o.write_csv("spectrum.csv", r["spectrum"])
    o.write_json("train_point_models.json", {"rows": r["models"]})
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


def route_row(r):
    """One seed of a seed study as a row of routes.csv: whether its two training-point models reproduce their training points,
    the flags its route is classified by, the class and the route."""
    return {
        "seed": r["seed"],
        "train_point_A_ok": r["models"][0]["success"],
        "train_point_B_ok": r["models"][1]["success"],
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
        "route_description": r["route_description"],
        "route": r["route"],
        "seconds": r["seconds"],
    }


def study_summary(res):
    """summary.json of a seed study: the seeds of each class, the seeds whose two training-point models both reproduce their
    training points, the share of class A over all seeds and over those, the Hopf points and the end of chaos over the seeds."""
    classes = {}
    for r in res:
        classes.setdefault(r["route_class"], []).append(r["seed"])
    both = [r["seed"] for r in res if all(s["success"] for s in r["models"])]
    A = [r["seed"] for r in res if r["route_class"] == "A"]
    A_both = [s for s in A if s in both]
    summary = {
        "n_seeds": len(res),
        "classes": dict(sorted(classes.items())),
        "both_train_point_models_pass": both,
        "n_both_train_point_models_pass": len(both),
        "class_A": A,
        "rate_all": len(A) / len(res),
        "class_A_given_train_point_pass": A_both,
        "rate_given_train_point_pass": (len(A_both) / len(both)) if both else None,
        "hopf_C+": distribution(r["flags"]["hp"] for r in res),
        "hopf_C-": distribution(r["flags"]["hm"] for r in res),
        "end_of_chaos": distribution(r["flags"]["end_of_chaos"] for r in res),
    }
    return summary
