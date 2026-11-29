"""Fig. 2 -- the Rossler (a, c) plane, fully observed (configs/rossler_full_observe/): the kinds

* ``rossler_plane``        -- the plane (``grid``), read point by point by the one procedure: the target (``model: truth``) or the
  barycentric mixture of the triangle's three vertex models (``model: mixture``);
* ``rossler_sections``     -- the long first-return maps (-y at the minima of y) of the chaotic points of a plane run and their
  kind (spiral / screw / funnel);
* ``rossler_curves``       -- the target's analytic bifurcation curves and the Hopf crossings of the census of plane runs;
* ``rossler_fixed_points`` -- the mixture's own fixed points followed along c by continuation, column by column: its Hopf curve,
  fold and Zero-Hopf point.
"""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rcbif.configuration_reservoir import build_reservoir
from rcbif.io import OUTPUTS, OutputDir, make_grid, read_csv
from rcbif.rossler_full_observe import continuation, curves, pred_point, return_map, tables
from rcbif.rossler_full_observe.setup import Setup
from rcbif.target_box import box_of_table

_T = {}  # the setup and, for the mixture, the triangle (reservoir and vertex models) and the box of the current configuration, in each process


def model_box(cfg, setup):
    """The box a model of ``cfg`` is held to (:mod:`rcbif.target_box`): the target's extent over the run's part of the plane (the
    rectangle of its grid), read from the target's run (``box_from``: its plane.csv)."""
    (a0, a1, _), (c0, c1, _) = cfg["grid"]["a"], cfg["grid"]["c"]

    def inside(r):
        return a0 - 1e-9 <= float(r["a"]) <= a1 + 1e-9 and c0 - 1e-9 <= float(r["c"]) <= c1 + 1e-9

    return box_of_table(OUTPUTS / cfg["box_from"] / "metrics" / "plane.csv", inside, 3, setup.th.box_margin)


def _init(cfg):
    if _T.get("key") == cfg["experiment"]:
        return
    _T.clear()
    _T["key"] = cfg["experiment"]
    _T["setup"] = setup = Setup.from_config(cfg)
    if cfg["model"] == "truth":
        return
    elif cfg["model"] == "mixture":
        _T["tri"] = pred_point.Triangle(setup, build_reservoir(cfg["rc"]["reservoir"], n_inputs=3), cfg["triangle"])
        if cfg["kind"] == "rossler_plane":  # the box of the plane's points
            _T["box"] = model_box(cfg, setup)
        elif cfg["kind"] in ("rossler_sections", "rossler_fixed_points"):
            pass  # no box: the long sections follow a plane run's attractors, the continuation the mixture's own fixed points
        else:
            raise ValueError(f"unknown kind {cfg['kind']!r} of a mixture run")
    else:
        raise ValueError(f"unknown model {cfg['model']!r}")


# ------------------------------------------------------------------------------------------------------------ the plane
def _job_plane(spec):
    cfg, a, c = spec
    _init(cfg)
    t0 = time.time()
    if cfg["model"] == "truth":
        row, end, sec, tail = pred_point.measure_truth_point(_T["setup"], a, c)
    elif cfg["model"] == "mixture":
        row, end, sec, tail = pred_point.measure_mixture_point(_T["tri"], a, c, _T["box"])
        row["moving_eigs"] = [complex(v) for v in _T["tri"].moving_eigs(a, c)]
    else:
        raise ValueError(f"unknown model {cfg['model']!r}")
    row["seconds"] = round(time.time() - t0, 1)
    keep = (
        cfg.get("tails", False) and tail is not None
    )  # the orbit itself, only where the run keeps it (a line, not a plane)
    return (
        row,
        (None if end is None else np.asarray(end, np.float64)),
        np.asarray(sec, np.float32),
        (np.asarray(tail, np.float32) if keep else None),
    )


def run_rossler_plane(cfg, out: OutputDir, workers, smoke):
    """The Rossler (a, c) plane (``grid``), read point by point by the one procedure: the target (``model: truth``) or the
    barycentric mixture of the triangle's three vertex models (``model: mixture``). Writes plane.csv (labels, exponents, the
    P1 / P2 census; for the mixture its weights and the moving eigenvalues), for the mixture spectrum.csv (:meth:`rcbif.configuration_reservoir.Reservoir.spectrum_rows`)
    and records.csv (the vertices' records, :func:`rcbif.rossler_full_observe.tables.write_records`), and raw/attractors.npz (the rank-1 attractor's end state and the x maxima of its tail at every point);
    with ``tails`` (a line of the plane, for the panels of its orbits), raw/tails.npz: that tail itself, in (x, y, z)."""
    pts = [(a, c) for a in make_grid(*cfg["grid"]["a"]).tolist() for c in make_grid(*cfg["grid"]["c"]).tolist()]
    if smoke:
        pts = pts[:: max(1, len(pts) // 12)][:12]
    extra = {"n_points": len(pts), "workers": workers, "smoke": smoke}
    _init(cfg)
    mixture = cfg["model"] == "mixture"
    if mixture:
        extra.update(
            reservoir=_T["tri"].res.hp, vertices=_T["tri"].vertex_rows, reach=_T["tri"].reach, box=_T["box"].as_dict()
        )
    out.snapshot(cfg, extra)
    if mixture:
        out.write_csv("spectrum.csv", _T["tri"].res.spectrum_rows(_T["tri"].W))
        tables.write_records(out, _T["setup"], _T["tri"].vertices)
    print(f"Rossler plane ({cfg['model']}): {len(pts)} points, {workers} workers", flush=True)
    t0 = time.time()
    rows, ends, secs, tails = [], {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(cfg,)) as ex:
        for k, (row, end, sec, tail) in enumerate(ex.map(_job_plane, [(cfg, a, c) for a, c in pts], chunksize=2)):
            row["index"] = k
            rows.append(row)
            if end is not None:
                ends[f"end_{k:05d}"] = end
            secs[f"sec_{k:05d}"] = sec
            if tail is not None:
                tails[f"tail_{k:05d}"] = tail
            if (k + 1) % 200 == 0 or k + 1 == len(pts):
                print(f"  {k + 1}/{len(pts)} [{time.time() - t0:.0f} s]", flush=True)
    out.write_csv("plane.csv", rows)
    np.savez_compressed(out.raw / "attractors.npz", ac=np.array(pts), **ends, **secs)
    if cfg.get("tails", False):
        np.savez_compressed(out.raw / "tails.npz", ac=np.array(pts), **tails)
    print(
        "labels: "
        + ", ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in rows).most_common())
        + f"; done in {time.time() - t0:.0f} s",
        flush=True,
    )


# --------------------------------------------------------------------------------------------------------- the sections
def _job_sections_loop(spec):
    cfg, a, c, end = spec
    _init(cfg)
    sequence = return_map.loop_sections(_T["tri"].loop(a, c), end, _T["setup"].sections)
    if sequence is None:
        return {"a": a, "c": c, "kind": "diverged"}, None
    return {"a": a, "c": c, **return_map.section_row(sequence, _T["setup"].return_map)}, sequence.astype(np.float32)


def run_rossler_sections(cfg, out: OutputDir, workers, smoke):
    """The long sections of every chaotic point of a plane run ``of`` (a section is needed only where the orbit is chaotic), and
    the extrema counts of their first-return maps (-y at the local minima of y, :func:`rcbif.rossler_full_observe.return_map.minima_minus_y`):
    spiral / screw / funnel, or banded / scattered; ``diverged`` where the long orbit leaves and ``no section`` where it does
    not turn. The points and the rank-1 attractors' end states are read from ``of``; the model (``model``: the target, or the
    mixture of the run's configs) is this run's. How long a section is taken is in classifier.json's ``sections``, how its
    map is read in ``return_map``. The sequences go to raw/sections.npz (y_<index>)."""
    src = OUTPUTS / cfg["of"]
    rows = read_csv(src / "metrics" / "plane.csv")
    z = np.load(src / "raw" / "attractors.npz")
    model = cfg["model"]
    if model not in ("truth", "mixture"):
        raise ValueError(f"unknown model {model!r}")
    _init(cfg)
    sel = [r for r in rows if r["label"] == "chaotic" and f"end_{int(r['index']):05d}" in z.files]
    if smoke:
        sel = sel[:6]
    out.snapshot(
        cfg,
        {
            "of": cfg["of"],
            "model": model,
            "n_points": len(sel),
            "points": "chaotic",
            "workers": workers,
            "smoke": smoke,
        },
    )
    print(f"sections of {cfg['of']} ({model}): {len(sel)} chaotic points", flush=True)
    t0 = time.time()
    res, raws = [], {}
    if model == "truth":
        a = np.array([float(r["a"]) for r in sel])
        c = np.array([float(r["c"]) for r in sel])
        st = np.array([z[f"end_{int(r['index']):05d}"] for r in sel])
        for lo in range(0, len(sel), 500):  # batches of 500 points
            sequences, dead = return_map.truth_sections(
                _T["setup"], a[lo : lo + 500], c[lo : lo + 500], st[lo : lo + 500]
            )
            for i, sequence in enumerate(sequences):
                k = lo + i
                r = {"index": int(sel[k]["index"]), "a": float(a[k]), "c": float(c[k])}
                r.update({"kind": "diverged"} if dead[i] else return_map.section_row(sequence, _T["setup"].return_map))
                res.append(r)
                raws[f"y_{int(sel[k]['index']):05d}"] = sequence.astype(np.float32)
            print(f"  {min(lo + 500, len(sel))}/{len(sel)} [{time.time() - t0:.0f} s]", flush=True)
    elif model == "mixture":
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(cfg,)) as ex:
            jobs = [(cfg, float(r["a"]), float(r["c"]), z[f"end_{int(r['index']):05d}"]) for r in sel]
            for k, (row, sequence) in enumerate(ex.map(_job_sections_loop, jobs, chunksize=2)):
                row = {"index": int(sel[k]["index"]), **row}
                res.append(row)
                if sequence is not None:
                    raws[f"y_{row['index']:05d}"] = sequence
                if (k + 1) % 200 == 0 or k + 1 == len(sel):
                    print(f"  {k + 1}/{len(sel)} [{time.time() - t0:.0f} s]", flush=True)
    out.write_csv("sections.csv", res)
    np.savez_compressed(out.raw / "sections.npz", **raws)
    print(
        "kinds (minima of y): "
        + ", ".join(f"{k} {v}" for k, v in Counter(r.get("kind") for r in res).most_common())
        + f"; done in {time.time() - t0:.0f} s",
        flush=True,
    )


# ------------------------------------------------------------------------------------------------------------ the curves
def run_rossler_curves(cfg, out: OutputDir, workers, smoke):
    """The bifurcation curves of the plane: the target's Hopf curves of P2 and P1, its fold and its Zero-Hopf point (analytic), and,
    for every plane experiment in ``of``, the Hopf crossings of P2 and P1 read off its census."""
    res = curves.analytic_curves(
        float(cfg["data"]["b"]), tuple(cfg["a_range"]), tuple(cfg["c_range"]), float(cfg["dc"])
    )
    for of in cfg["of"]:
        rows = read_csv(OUTPUTS / of / "metrics" / "plane.csv")
        res[of] = {"hopf_P2": curves.census_crossings(rows, "P2"), "hopf_P1": curves.census_crossings(rows, "P1")}
        print(f"  {of}: census Hopf crossings P2 {len(res[of]['hopf_P2'])}, P1 {len(res[of]['hopf_P1'])}", flush=True)
    out.snapshot(cfg, {"of": cfg["of"]})
    out.write_json("curves.json", res)
    print(
        f"analytic: Hopf P2 {len(res['hopf_P2'])} points, Hopf P1 {len(res['hopf_P1'])}, fold {len(res['fold'])}; Zero-Hopf {res['zero_hopf']}",
        flush=True,
    )


# -------------------------------------------------------------------------------------- the mixture's own fixed points
def _job_fixed_points(spec):
    cfg, a = spec
    _init(cfg)
    t0 = time.time()
    rows, bifurcations, column = continuation.track_column(_T["tri"], a, cfg["c_window"], cfg["continuation"])
    column["seconds"] = round(time.time() - t0, 1)
    return rows, bifurcations, column


def run_rossler_fixed_points(cfg, out: OutputDir, workers, smoke):
    """The mixture's own fixed points on the columns ``columns`` (a: lowest, highest, step) of the window ``c_window``, each column
    followed along c by continuation (``continuation``: the steps of the arclength), for the RC's own Hopf curve, fold and Zero-Hopf
    point -- the census of the plane runs names fixed points by the target's equilibria and so records nothing below the target's
    fold. Writes fixed_points.csv (the branch of every column, one row per point), bifurcations.csv (one row per fold or Hopf point,
    solved by Newton on its augmented system) and events.json (per column: the Hopf points, the fold and the complex pair's modulus
    on it, why the branch ended; and the Zero-Hopf point, solved by Newton on the fold's and the Hopf point's conditions together)."""
    a_vals = make_grid(*cfg["columns"]).tolist()
    if smoke:
        a_vals = a_vals[:: max(1, len(a_vals) // 4)][:4]
    _init(cfg)
    out.snapshot(
        cfg,
        {
            "reservoir": _T["tri"].res.hp,
            "vertices": _T["tri"].vertex_rows,
            "reach": _T["tri"].reach,
            "n_columns": len(a_vals),
            "workers": workers,
            "smoke": smoke,
        },
    )
    print(
        f"Rossler fixed points (mixture): {len(a_vals)} columns, c in {cfg['c_window']}, {workers} workers",
        flush=True,
    )
    t0 = time.time()
    rows, bifurcations, columns = [], [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(cfg,)) as ex:
        for rr, bb, column in ex.map(_job_fixed_points, [(cfg, a) for a in a_vals]):
            rows += rr
            bifurcations += bb
            columns.append(column)
            failed = sum(not b["converged"] for b in bb)
            print(
                f"  a={column['a']:.3f}: Hopf {column['hopf']}, fold {column['fold']} (|pair| there {column['pair_mod_at_fold']}), "
                f"{column['n_points']} points down to c = {column['lowest_c']}, {column['ended']}"
                + (f", {failed} NOT CONVERGED" if failed else "")
                + f" [{column['seconds']} s]",
                flush=True,
            )
    zh = continuation.zero_hopf_point(_T["tri"], bifurcations)
    out.write_csv("fixed_points.csv", rows)
    out.write_csv("bifurcations.csv", [{k: v for k, v in b.items() if k != "state"} for b in bifurcations])
    out.write_json(
        "events.json",
        {
            "columns": columns,
            "zero_hopf": [zh["a"], zh["c"]] if zh is not None and zh["converged"] else None,
            "zero_hopf_point": zh,
            "c_window": cfg["c_window"],
            "continuation": cfg["continuation"],
            "seconds": round(time.time() - t0, 1),
        },
    )
    print(
        f"== Zero-Hopf point of the mixture (a multiplier 1 and a complex pair on the unit circle): {zh}; {len(rows)} points, "
        f"{len(bifurcations)} bifurcation points; done in {time.time() - t0:.0f} s"
    )


KINDS = {
    "rossler_plane": run_rossler_plane,
    "rossler_sections": run_rossler_sections,
    "rossler_curves": run_rossler_curves,
    "rossler_fixed_points": run_rossler_fixed_points,
}
