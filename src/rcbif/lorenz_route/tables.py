"""The Lorenz route, the tables of a run: what a sweep and a seed study write (metrics/*.csv, summary.json), from the rows the
run has measured. Nothing is measured here: a seed study's summary only counts, and takes medians and ranges.
"""

from __future__ import annotations

from collections import Counter

import numpy as np


def write_sweep_tables(out, rows, secs):
    """points.csv, fixed_points.csv, maxima.csv (the maxima the diagram is drawn over, on the rank-1 attractor, ``secs``: of the
    section channel, or of |x| for a readout of x alone), root_locus.csv and separatrix.csv of a sweep."""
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
                "leads_to": f["leads_to"],
                "cycle_around": f["cycle_around"],
            }
            for r in rows
            for f in r["fixed_points"]
        ],
    )
    write_maxima(out, "maxima.csv", rows, secs)
    out.write_csv(
        "root_locus.csv",
        [{"x": r["x"], "k": j, "re": v.real, "im": v.imag} for r in rows for j, v in enumerate(r["moving_eigs"])],
    )
    out.write_csv("separatrix.csv", [b for r in rows for b in r.get("separatrix", [])])


def write_maxima(out, name, rows, secs):
    """A table of maxima on the rank-1 attractor (``secs``, by grid point), one row per grid point: x, label, source, values."""
    out.write_csv(
        name,
        [
            {"x": r["x"], "label": r["label"], "source": "rank1", "values": np.asarray(secs[f"sec_{k:05d}"], float)}
            for k, r in enumerate(rows)
        ],
    )


def first_above(crossings, x0):
    """The first of the Hopf crossings ``crossings`` above ``x0``, or None: the one a seed study of lorenz_full_observe follows
    (``x0``, the training points' end of the sweep)."""
    return next((x for x in sorted(crossings) if x > x0), None)


def nearest(crossings, x0):
    """The one of the Hopf crossings ``crossings`` nearest ``x0``, or None: the one a seed study of lorenz_partial_observe
    follows (``x0``, the target's Hopf point; the training points lie above it)."""
    return min(crossings, key=lambda x: abs(x - x0)) if crossings else None


def label_count(ev, label):
    """How many grid points of a sweep have the rank-1 label ``label`` (read off the events' ``labels``)."""
    return sum(1 for _, q in ev["labels"] if q == label)


def lowest_interval(intervals):
    """The lowest of the intervals over which a branch starts to go over to the other side (the events' ``homoclinic_+`` or
    ``homoclinic_-``, in increasing x), or None."""
    return intervals[0] if intervals else None


def seed_row(r, hopf_keys):
    """One seed and method of a seed study as a row of seeds.csv: its fit and its events. ``hopf_keys`` name the two entries
    of the seed that hold the Hopf point of C+ and of C- the study follows (the figure's choice among the crossings)."""
    return {
        "seed": r["seed"],
        "method": r["method"],
        "fit_max": max(v["fit"] for v in r["fits"].values()),
        "readout_rank": "|".join(str(v["readout"]["rank"]) for v in r["fits"].values()),
        "origin_unstable": r["events"]["origin_unstable"],
        "origin_stable": np.asarray(r["events"]["origin_stable"], float).ravel(),
        "origin_loss_kinds": "|".join(d["kind"] for d in r["events"]["origin_losses"]),
        "pitchfork": r["events"]["pitchfork"],
        "pitchfork_between": np.asarray(r["events"]["pitchfork_between"] or [], float),
        "mirror_pair_from": r["events"]["mirror_pair_from"],
        "homoclinic_+": np.asarray(lowest_interval(r["events"]["homoclinic_+"]) or [], float),
        "homoclinic_-": np.asarray(lowest_interval(r["events"]["homoclinic_-"]) or [], float),
        "branch_chaos_+": r["events"]["branch_chaos_+"],
        "branch_chaos_-": r["events"]["branch_chaos_-"],
        "hopf_C+": np.asarray(r["events"]["hopf_C+"], float),
        "hopf_C-": np.asarray(r["events"]["hopf_C-"], float),
        "hopf_C+_kind": "|".join(r["events"]["hopf_C+_kind"]),
        "hopf_C-_kind": "|".join(r["events"]["hopf_C-_kind"]),
        "hopf_C+_kind_x": np.asarray([np.nan if v is None else v for v in r["events"]["hopf_C+_kind_x"]], float),
        "hopf_C-_kind_x": np.asarray([np.nan if v is None else v for v in r["events"]["hopf_C-_kind_x"]], float),
        hopf_keys[0]: r[hopf_keys[0]],
        hopf_keys[1]: r[hopf_keys[1]],
        "chaos_from": r["events"]["chaos_from"],
        "leaves_from": r["events"]["leaves_from"],
        "n_chaotic": label_count(r["events"], "chaotic"),
        "n_diverged": label_count(r["events"], "diverged"),
        "n_unresolved": label_count(r["events"], "unresolved"),
        **({"moved_count": np.asarray(r["events"]["moved_count"], float)} if "moved_count" in r["events"] else {}),
        "seconds": r["events"]["seconds"],
    }


def getters(hopf_keys):
    """What summary.json reports of every seed, for each method: (name, how it is read off a seed). ``homoclinic_+`` and
    ``homoclinic_-`` are the upper end of the lowest interval over which the branch starts to go over to the other side."""
    return (
        ("origin_unstable", lambda r: r["events"]["origin_unstable"]),
        ("pitchfork", lambda r: r["events"]["pitchfork"]),
        ("homoclinic_+", lambda r: (lowest_interval(r["events"]["homoclinic_+"]) or [None, None])[1]),
        ("homoclinic_-", lambda r: (lowest_interval(r["events"]["homoclinic_-"]) or [None, None])[1]),
        ("branch_chaos_+", lambda r: r["events"]["branch_chaos_+"]),
        ("branch_chaos_-", lambda r: r["events"]["branch_chaos_-"]),
        (hopf_keys[0], lambda r: r[hopf_keys[0]]),
        (hopf_keys[1], lambda r: r[hopf_keys[1]]),
        ("chaos_from", lambda r: r["events"]["chaos_from"]),
        ("leaves_from", lambda r: r["events"]["leaves_from"]),
    )


def kind_at(ev, name, crossing):
    """The kind of the Hopf crossing of ``name`` (C+ or C-) at ``crossing`` (one of the event's crossings, or None)."""
    if crossing is None:
        return None
    return ev[f"hopf_{name}_kind"][ev[f"hopf_{name}"].index(crossing)]


def method_summary(seed_rows, hopf_keys):
    """One method of a seed study in summary.json: over its seeds ``seed_rows``, how many never have a stable origin, how the
    origin first loses stability, and each quantity of :func:`getters` (how many seeds have it, its median and range, its value
    by seed)."""
    summary = {"origin_never_stable": sum(1 for r in seed_rows if not r["events"]["origin_stable"])}
    summary["first_origin_loss_kind"] = {
        r["seed"]: (r["events"]["origin_losses"][0]["kind"] if r["events"]["origin_losses"] else None)
        for r in seed_rows
    }
    for name, key in zip(("C+", "C-"), hopf_keys):  # the kind of the Hopf point the study follows, by seed
        kinds = {r["seed"]: kind_at(r["events"], name, r[key]) for r in seed_rows}
        summary[f"{key}_kind"] = {
            "counts": dict(sorted(Counter(v for v in kinds.values() if v is not None).items())),
            "by_seed": kinds,
        }
    for key, get in getters(hopf_keys):
        by_seed = {r["seed"]: get(r) for r in seed_rows}
        found = [x for x in by_seed.values() if x is not None]
        summary[key] = {
            "found": len(found),
            "of": len(seed_rows),
            "median": float(np.median(found)) if found else None,
            "min": min(found) if found else None,
            "max": max(found) if found else None,
            "by_seed": by_seed,
        }
    return summary
