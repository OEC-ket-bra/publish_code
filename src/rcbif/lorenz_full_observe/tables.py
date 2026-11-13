"""Fig. 1, the tables of a run: what a sweep and a seed study write (metrics/*.csv), from the rows the runner has measured.
Nothing is computed here but the records of the training points, which records.csv lists.
"""

from __future__ import annotations

import numpy as np

from rcbif.lorenz_full_observe import train_point


def write_sweep_tables(out, rows, secs):
    """points.csv, fixed_points.csv, maxima.csv (the z maxima of the rank-1 attractor, ``secs``), root_locus.csv and
    separatrix.csv of a sweep."""
    out.write_csv(
        "points.csv",
        [{k: v for k, v in r.items() if k not in ("fixed_points", "moving_eigs", "separatrix")} for r in rows],
    )
    out.write_csv(
        "fixed_points.csv",
        [
            {
                "x": r["x"],
                "class": f["class"],
                "stable": f["stable"],
                "saturation": f["saturation"],
                "readout": f["readout"],
                "mod1": f["mods"][0],
                "mod2": f["mods"][1] if len(f["mods"]) > 1 else None,
                "mod3": f["mods"][2] if len(f["mods"]) > 2 else None,
                "pair_mod": f["pair_mod"],
                "mu1_re": f["mu1"][0],
                "mu1_im": f["mu1"][1],
            }
            for r in rows
            for f in r["fixed_points"]
        ],
    )
    out.write_csv(
        "maxima.csv",
        [
            {"x": r["x"], "label": r["label"], "source": "rank1", "values": np.asarray(secs[f"sec_{k:05d}"], float)}
            for k, r in enumerate(rows)
        ],
    )
    out.write_csv(
        "root_locus.csv",
        [{"x": r["x"], "k": j, "re": v.real, "im": v.imag} for r in rows for j, v in enumerate(r["moving_eigs"])],
    )
    out.write_csv("separatrix.csv", [b for r in rows for b in r.get("separatrix", [])])


def write_records(out, setup, train_points):
    """records.csv: the records the models of the training points were fitted on, the warm-up rows flagged."""
    out.write_csv(
        "records.csv",
        [
            {
                "rho": float(rho),
                "start": k,
                "step": i,
                "warm": i < setup.warm,
                "x": float(u[i, 0]),
                "y": float(u[i, 1]),
                "z": float(u[i, 2]),
            }
            for rho in train_points
            for k, u in enumerate(train_point.records(setup, float(rho)))
            for i in range(u.shape[0])
        ],
    )


def count(ev, lab):
    return sum(1 for _, q in ev["labels"] if q == lab)


def first(intervals):  # the lowest interval where a branch starts to go over to the other side, or None
    return intervals[0] if intervals else None


def seed_row(r):
    """One seed and method of a seed study as a row of seeds.csv: its fit and its events."""
    return {
        "seed": r["seed"],
        "method": r["method"],
        "fit_max": max(v["fit"] for v in r["fits"].values()),
        "readout_rank": "|".join(str(v["readout"]["rank"]) for v in r["fits"].values()),
        "origin_unstable": r["events"]["origin_unstable"],
        "origin_stable": np.asarray(r["events"]["origin_stable"], float).ravel(),
        "origin_loss_kinds": "|".join(d["kind"] for d in r["events"]["origin_losses"]),
        "pitchfork": r["events"]["pitchfork"],
        "pitchfork_asymmetry": r["events"]["pitchfork_asymmetry"],
        "mirror_pair_from": r["events"]["mirror_pair_from"],
        "homoclinic_+": np.asarray(first(r["events"]["homoclinic_+"]) or [], float),
        "homoclinic_-": np.asarray(first(r["events"]["homoclinic_-"]) or [], float),
        "branch_chaos_+": r["events"]["branch_chaos_+"],
        "branch_chaos_-": r["events"]["branch_chaos_-"],
        "hopf_C+": np.asarray(r["events"]["hopf_C+"], float),
        "hopf_C-": np.asarray(r["events"]["hopf_C-"], float),
        "hopf_C+_above": r["hopf_C+_above"],
        "hopf_C-_above": r["hopf_C-_above"],
        "chaos_from": r["events"]["chaos_from"],
        "leaves_from": r["events"]["leaves_from"],
        "n_chaotic": count(r["events"], "chaotic"),
        "n_diverged": count(r["events"], "diverged"),
        "n_saturated": count(r["events"], "saturated"),
        "n_unresolved": count(r["events"], "unresolved"),
        **({"moved_count": np.asarray(r["events"]["moved_count"], float)} if "moved_count" in r["events"] else {}),
        "seconds": r["events"]["seconds"],
    }


# what summary.json reports of every seed, for each method
GETTERS = (
    ("origin_unstable", lambda r: r["events"]["origin_unstable"]),
    ("pitchfork", lambda r: r["events"]["pitchfork"]),
    ("pitchfork_asymmetry", lambda r: r["events"]["pitchfork_asymmetry"]),
    ("homoclinic_+", lambda r: (first(r["events"]["homoclinic_+"]) or [None, None])[1]),
    ("homoclinic_-", lambda r: (first(r["events"]["homoclinic_-"]) or [None, None])[1]),
    ("branch_chaos_+", lambda r: r["events"]["branch_chaos_+"]),
    ("branch_chaos_-", lambda r: r["events"]["branch_chaos_-"]),
    ("hopf_C+_above", lambda r: r["hopf_C+_above"]),
    ("hopf_C-_above", lambda r: r["hopf_C-_above"]),
    ("chaos_from", lambda r: r["events"]["chaos_from"]),
    ("leaves_from", lambda r: r["events"]["leaves_from"]),
)


def method_summary(rr):
    """One method of a seed study in summary.json: over its seeds ``rr``, how many never have a stable origin, how the origin
    first loses stability, and each quantity of ``GETTERS`` (how many seeds have it, its median and range, its value by seed)."""
    summary = {"origin_never_stable": sum(1 for r in rr if not r["events"]["origin_stable"])}
    summary["first_origin_loss_kind"] = {
        r["seed"]: (r["events"]["origin_losses"][0]["kind"] if r["events"]["origin_losses"] else None) for r in rr
    }
    for key, get in GETTERS:
        v = {r["seed"]: get(r) for r in rr}
        f = [x for x in v.values() if x is not None]
        summary[key] = {
            "found": len(f),
            "of": len(rr),
            "median": float(np.median(f)) if f else None,
            "min": min(f) if f else None,
            "max": max(f) if f else None,
            "by_seed": v,
        }
    return summary
