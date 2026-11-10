"""Fig. 2 -- the Rossler (a, c) plane, fully observed (configs/rossler_full_observe/): the kinds

* ``rossler_plane``        -- the plane (``grid``) or a segment through it (``path``), read point by point by the one procedure: the
  target (``model: truth``) or the barycentric mixture of the triangle's three vertex models (``model: mixture``);
* ``rossler_sections``     -- the long first-return maps (Barrio's section) of the points of a plane or path run and their kind
  (spiral / screw / funnel);
* ``rossler_curves``       -- the target's analytic bifurcation curves and the Hopf crossings of the census of plane runs;
* ``rossler_fixed_points`` -- the mixture's own fixed points followed along c by continuation, column by column: its Hopf curve,
  fold and Zero-Hopf point.
"""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rcbif import rossler_ac as R
from rcbif import rossler_plane as RP
from rcbif.configuration_reservoir import build_reservoir
from rcbif.io import OUTPUTS, OutputDir, make_grid, read_csv

_T = {}  # the setup and, for the mixture, the triangle (reservoir and vertex models) of the current configuration, in each process


def _init(cfg):
    if _T.get("key") == cfg["experiment"]:
        return
    _T.clear()
    _T["key"] = cfg["experiment"]
    _T["setup"] = setup = R.Setup.from_config(cfg)
    if cfg["model"] == "mixture":
        _T["tri"] = RP.Triangle(setup, build_reservoir(cfg["rc"]["reservoir"], n_inputs=3), cfg["triangle"])


def spectrum_rows(tri):
    """The reservoir's eigenvalues, flagged where the closed loop moves them (the root locus figure). For the random input layer,
    which moves every eigenvalue, the closed loop's eigenvalues at each vertex model, flagged outside the disc of A_0."""
    res = tri.res
    if res.hp["input_layer"] == "random":
        disc = float(np.max(np.abs(res.lam0))) * (1.0 + 1e-6)
        return [
            {"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(abs(v) > disc), "model": k}
            for k, W in enumerate(tri.W)
            for v in np.linalg.eigvals(res.A + res.W_in @ W)
        ]
    a_eigs = np.linalg.eigvals(res.A)
    r_eigs = np.linalg.eigvals(res.R)
    return [
        {"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(np.min(np.abs(r_eigs - v)) < 1e-8)}
        for v in a_eigs
    ]


# ------------------------------------------------------------------------------------------------- the plane and its paths
def _job_plane(spec):
    cfg, a, c = spec
    _init(cfg)
    t0 = time.time()
    if cfg["model"] == "truth":
        row, end, sec = RP.measure_truth_point(_T["setup"], a, c)
    else:
        row, end, sec = RP.measure_mixture_point(_T["tri"], a, c)
        row["moving_eigs"] = [complex(v) for v in _T["tri"].moving_eigs(a, c)]
    row["seconds"] = round(time.time() - t0, 1)
    return row, (None if end is None else np.asarray(end, np.float64)), np.asarray(sec, np.float32)


def run_rossler_plane(cfg, out: OutputDir, workers, smoke):
    """The Rossler (a, c) plane (``grid``) or a segment through it (``path``), read point by point by the one procedure: the target
    (``model: truth``) or the barycentric mixture of the triangle's three vertex models (``model: mixture``). Writes plane.csv
    (labels, exponents, the P1 / P2 census; for the mixture its weights and the moving eigenvalues), for the mixture spectrum.csv
    (:func:`spectrum_rows`), and raw/attractors.npz (the rank-1 attractor's end state and the x maxima of its tail at every point;
    the maxima also as metrics/maxima.csv on a path)."""
    if "path" in cfg:  # n points from start to end in (a, c), and their parameter t in [0, 1]
        A, B = np.asarray(cfg["path"]["start"], float), np.asarray(cfg["path"]["end"], float)
        ts = np.linspace(0.0, 1.0, int(cfg["path"]["n"]))
        pts = [(round(float(A[0] + s * (B[0] - A[0])), 9), round(float(A[1] + s * (B[1] - A[1])), 9)) for s in ts]
    else:
        pts = [(a, c) for a in make_grid(*cfg["grid"]["a"]).tolist() for c in make_grid(*cfg["grid"]["c"]).tolist()]
        ts = None
    if smoke:
        pts = pts[:: max(1, len(pts) // 12)][:12]
        ts = None if ts is None else ts[:: max(1, len(ts) // 12)][:12]
    extra = {"n_points": len(pts), "workers": workers, "smoke": smoke}
    _init(cfg)
    mixture = cfg["model"] == "mixture"
    if mixture:
        extra.update(reservoir=_T["tri"].res.hp, vertices=_T["tri"].vertex_rows, reach=_T["tri"].reach)
    out.snapshot(cfg, extra)
    if mixture:
        out.write_csv("spectrum.csv", spectrum_rows(_T["tri"]))
    print(f"Rossler plane ({cfg['model']}): {len(pts)} points, {workers} workers", flush=True)
    t0 = time.time()
    rows, ends, secs, maxima = [], {}, {}, []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(cfg,)) as ex:
        for k, (row, end, sec) in enumerate(ex.map(_job_plane, [(cfg, a, c) for a, c in pts], chunksize=2)):
            row["index"] = k
            if ts is not None:
                row["t"] = float(ts[k])
                maxima.append(
                    {
                        "t": float(ts[k]),
                        "a": row["a"],
                        "c": row["c"],
                        "label": row["label"],
                        "values": np.asarray(sec, float),
                    }
                )
            rows.append(row)
            if end is not None:
                ends[f"end_{k:05d}"] = end
            secs[f"sec_{k:05d}"] = sec
            if (k + 1) % 200 == 0 or k + 1 == len(pts):
                print(f"  {k + 1}/{len(pts)} [{time.time() - t0:.0f} s]", flush=True)
    out.write_csv("plane.csv", rows)
    np.savez_compressed(out.raw / "attractors.npz", ac=np.array(pts), **ends, **secs)
    if maxima:
        out.write_csv("maxima.csv", maxima)
    print(
        "labels: "
        + ", ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in rows).most_common())
        + f"; done in {time.time() - t0:.0f} s",
        flush=True,
    )


# --------------------------------------------------------------------------------------------------------- the sections
def _job_sections_loop(spec):
    cfg, a, c, end, tail = spec
    _init(cfg)
    xs, ys, tl = RP.loop_sections(_T["tri"].loop(a, c), end, a, c, _T["setup"].b, tail=tail)
    if xs is None:
        return {"a": a, "c": c, "kind_y": "diverged"}, None, None, None
    return (
        {"a": a, "c": c, **RP.section_row(xs, ys)},
        xs.astype(np.float32),
        ys.astype(np.float32),
        (None if tl is None else tl.astype(np.float32)),
    )


def run_rossler_sections(cfg, out: OutputDir, workers, smoke):
    """The long sections of every chaotic or unresolved point of a plane (or path) run ``of`` (``points: all``: of every point with
    an end state), and the extrema counts of their first-return maps (x maxima; Barrio's section -y at x = x_P2, dx/dt > 0): spiral
    / screw / funnel / banded. The points and the rank-1 attractors' end states are read from ``of``; the model (``model``: the
    target, or the mixture of the run's configs) is this run's. The target is integrated from the end state as one batch (2000 x
    maxima per point, at most 15000 tu, 500 tu discarded); the mixture's loop runs 250000 steps from its end state (the first 10000
    dropped). With ``tail`` (steps) the orbit's last states go to raw/sections.npz too (tail_<index>; the animated line)."""
    src = OUTPUTS / cfg["of"]
    rows = read_csv(src / "metrics" / "plane.csv")
    z = np.load(src / "raw" / "attractors.npz")
    model = cfg["model"]
    _init(cfg)
    tail = int(cfg.get("tail", 0))
    every = cfg.get("points", "chaotic") == "all"
    sel = [
        r
        for r in rows
        if (every or r["label"] in ("chaotic", "unresolved")) and f"end_{int(r['index']):05d}" in z.files
    ]
    if smoke:
        sel = sel[:6]
    out.snapshot(
        cfg,
        {
            "of": cfg["of"],
            "model": model,
            "n_points": len(sel),
            "points": "all" if every else "chaotic / unresolved",
            "tail": tail,
            "eta": RP.ETA,
            "workers": workers,
            "smoke": smoke,
        },
    )
    print(
        f"sections of {cfg['of']} ({model}): {len(sel)} {'points' if every else 'chaotic / unresolved points'}",
        flush=True,
    )
    t0 = time.time()
    res, raws = [], {}
    if model == "truth":
        a = np.array([float(r["a"]) for r in sel])
        c = np.array([float(r["c"]) for r in sel])
        st = np.array([z[f"end_{int(r['index']):05d}"] for r in sel])
        for lo in range(0, len(sel), 500):  # batches of 500 points
            xs, ys, dead, tails = RP.truth_sections(
                _T["setup"], a[lo : lo + 500], c[lo : lo + 500], st[lo : lo + 500], tail=tail
            )
            for i in range(len(xs)):
                k = lo + i
                r = {"index": int(sel[k]["index"]), "a": float(a[k]), "c": float(c[k])}
                r.update({"kind_y": "escaped"} if dead[i] else RP.section_row(xs[i], ys[i]))
                res.append(r)
                raws[f"x_{int(sel[k]['index']):05d}"] = xs[i].astype(np.float32)
                raws[f"y_{int(sel[k]['index']):05d}"] = ys[i].astype(np.float32)
                if tails is not None and not dead[i]:
                    raws[f"tail_{int(sel[k]['index']):05d}"] = tails[i].astype(np.float32)
            print(f"  {min(lo + 500, len(sel))}/{len(sel)} [{time.time() - t0:.0f} s]", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(cfg,)) as ex:
            jobs = [(cfg, float(r["a"]), float(r["c"]), z[f"end_{int(r['index']):05d}"], tail) for r in sel]
            for k, (row, xs, ys, tl) in enumerate(ex.map(_job_sections_loop, jobs, chunksize=2)):
                row["index"] = int(sel[k]["index"])
                res.append(row)
                if xs is not None:
                    raws[f"x_{row['index']:05d}"] = xs
                    raws[f"y_{row['index']:05d}"] = ys
                if tl is not None:
                    raws[f"tail_{row['index']:05d}"] = tl
                if (k + 1) % 200 == 0 or k + 1 == len(sel):
                    print(f"  {k + 1}/{len(sel)} [{time.time() - t0:.0f} s]", flush=True)
    out.write_csv("sections.csv", res)
    np.savez_compressed(out.raw / "sections.npz", **raws)
    print(
        "kinds (Barrio's section): "
        + ", ".join(f"{k} {v}" for k, v in Counter(r.get("kind_y") for r in res).most_common())
        + f"; done in {time.time() - t0:.0f} s",
        flush=True,
    )


# ------------------------------------------------------------------------------------------------------------ the curves
def run_rossler_curves(cfg, out: OutputDir, workers, smoke):
    """The bifurcation curves of the plane: the target's Hopf curves of P2 and P1, its fold and its Zero-Hopf point (analytic), and,
    for every plane experiment in ``of``, the Hopf crossings of P2 and P1 read off its census."""
    res = RP.analytic_curves(float(cfg["data"]["b"]), c_range=tuple(cfg["c_range"]), dc=float(cfg["dc"]))
    for of in cfg["of"]:
        rows = read_csv(OUTPUTS / of / "metrics" / "plane.csv")
        res[of] = {"hopf_P2": RP.census_crossings(rows, "P2"), "hopf_P1": RP.census_crossings(rows, "P1")}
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
    rows, bifurcations, column = RP.track_column(_T["tri"], a, cfg["c_window"], cfg["continuation"])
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
    zh = RP.zero_hopf_point(_T["tri"], bifurcations)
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
