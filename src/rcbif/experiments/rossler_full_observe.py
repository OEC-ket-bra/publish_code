"""Fig. 2 -- the Rossler (a, c) plane, fully observed (configs/rossler_full_observe): the kinds

* ``rossler_plane``        -- the plane (``grid``) or a segment through it (``path``), read point by point by the one procedure: the
  target (``model: truth``) or the barycentric mixture of the triangle's three vertex models (``model: mixture``);
* ``rossler_sections``     -- the long first-return maps (Barrio's section) of the points of a plane or path run and their kind
  (spiral / screw / funnel);
* ``rossler_curves``       -- the target's analytic bifurcation curves and the Hopf crossings of every plane run's census;
* ``rossler_fixed_points`` -- the mixture's own fixed points tracked downwards in c on a window: its Hopf curve, fold and Zero-Hopf
  point.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rcbif import rossler_ac as R
from rcbif import rossler_plane as RP
from rcbif.io import OUTPUTS, OutputDir
from rcbif.reservoir import build_symmetric

_T = {}  # the triangle (reservoir and vertex models) of the current configuration, in each process


def _rossler_reservoir(cfg, gain):
    r = cfg["reservoir"]
    return build_symmetric(
        r["seed"], gain=gain, n=r["n"], sr=r["spectral_radius"], d_in=3, bias=r["bias"], selection=r["selection"]
    )


def _init_triangle(cfg):
    if cfg.get("model", "truth") != "truth" and "tri" not in _T:
        _T["tri"] = RP.Triangle(_rossler_reservoir(cfg, float(cfg["input_strength"])), cfg["triangle"])


def grid_points(g):
    ga, gc = g["a"], g["c"]
    return [
        (round(float(a), 6), round(float(c), 6))
        for a in np.arange(ga[0], ga[1] + 1e-9, ga[2])
        for c in np.arange(gc[0], gc[1] + 1e-9, gc[2])
    ]


def path_points(p):
    """Points along a segment from ``start`` to ``end`` (in (a, c)), ``n`` of them, and their parameter t in [0, 1]."""
    A, B = np.asarray(p["start"], float), np.asarray(p["end"], float)
    t = np.linspace(0.0, 1.0, int(p["n"]))
    return [(round(float(A[0] + s * (B[0] - A[0])), 9), round(float(A[1] + s * (B[1] - A[1])), 9)) for s in t], t


def csv_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        yield from csv.DictReader(fh)


def spectrum_rows(tri):
    """The reservoir's eigenvalues, flagged where the closed loop moves them (the root locus figure). For the random input layer,
    which moves every eigenvalue, the closed loop's eigenvalues at each vertex model, flagged outside the disc of A_0."""
    res = tri.res
    if res.cfg.get("selection") == "random":
        disc = float(np.max(np.abs(res.lam0))) * (1.0 + 1e-6)
        return [
            {"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(abs(v) > disc), "model": k}
            for k, W in enumerate(tri.W)
            for v in np.linalg.eigvals(res.a + res.w_in @ W)
        ]
    a_eigs = np.linalg.eigvals(res.a)
    r_eigs = np.linalg.eigvals(res.r)
    return [
        {"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(np.min(np.abs(r_eigs - v)) < 1e-8)}
        for v in a_eigs
    ]


# ------------------------------------------------------------------------------------------------- the plane and its paths
def _job_plane(spec):
    cfg, a, c = spec
    t0 = time.time()
    if cfg.get("model", "truth") == "truth":
        row, end, sec = RP.measure_truth_point(a, c)
    else:
        _init_triangle(cfg)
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
    if "path" in cfg:
        pts, ts = path_points(cfg["path"])
    else:
        pts = grid_points(cfg["grid"])
        ts = None
    if smoke:
        pts = pts[:: max(1, len(pts) // 12)][:12]
        ts = None if ts is None else ts[:: max(1, len(ts) // 12)][:12]
    extra = {
        "lambda1_gate": R.LAMBDA1_GATE,
        "windows": R.WINDOWS.__dict__,
        "record": R.RECORD,
        "dt": R.DT,
        "start": R.START,
        "n_points": len(pts),
        "workers": workers,
        "smoke": smoke,
    }
    mixture = cfg.get("model", "truth") != "truth"
    if mixture:
        _init_triangle(cfg)
        extra.update(reservoir=_T["tri"].res.cfg, vertices=_T["tri"].vertex_rows, reach=_T["tri"].reach)
    out.snapshot(cfg, extra)
    if mixture:
        out.write_csv("spectrum.csv", spectrum_rows(_T["tri"]))
    print(f"Rossler plane ({cfg.get('model', 'truth')}): {len(pts)} points, {workers} workers", flush=True)
    t0 = time.time()
    rows, ends, secs, maxima = [], {}, {}, []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_triangle, initargs=(cfg,)) as ex:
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
    _init_triangle(cfg)
    xs, ys, tl = RP.loop_sections(_T["tri"].loop(a, c), end, a, c, tail=tail)
    if xs is None:
        return {"a": a, "c": c, "kind_y": "diverged"}, None, None, None
    return (
        {"a": a, "c": c, **RP.section_row(xs, ys)},
        xs.astype(np.float32),
        ys.astype(np.float32),
        (None if tl is None else tl.astype(np.float32)),
    )


def run_rossler_sections(cfg, out: OutputDir, workers, smoke):
    """The long sections of every chaotic or unresolved point of a plane (or path) experiment ``of`` (``points: all``: of every point
    with an end state), and the extrema counts of their first-return maps (x maxima; Barrio's section -y at x = x_P2, dx/dt > 0):
    spiral / screw / funnel / banded. The target is integrated from the rank-1 attractor's end state as one batch (2000 x maxima per
    point, at most 15000 tu, 500 tu discarded); the mixture's loop runs 250000 steps from its end state (the first 10000 dropped).
    With ``tail`` (steps) the orbit's last states go to raw/sections.npz too (tail_<index>; the animated line)."""
    src = OUTPUTS / cfg["of"]
    rows = list(csv_rows(src / "metrics" / "plane.csv"))
    snap = json.load(open(src / "metrics" / "config_snapshot.json", encoding="utf-8"))
    z = np.load(src / "raw" / "attractors.npz")
    model = snap["config"].get("model", "truth")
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
            xs, ys, dead, tails = RP.truth_sections(a[lo : lo + 500], c[lo : lo + 500], st[lo : lo + 500], tail=tail)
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
        cfg_m = dict(snap["config"])
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_triangle, initargs=(cfg_m,)) as ex:
            jobs = [(cfg_m, float(r["a"]), float(r["c"]), z[f"end_{int(r['index']):05d}"], tail) for r in sel]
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
    res = RP.analytic_curves(c_range=tuple(cfg.get("c_range", (0.1, 12.0))), dc=float(cfg.get("dc", 0.01)))
    for of in cfg["of"]:
        rows = list(csv_rows(OUTPUTS / of / "metrics" / "plane.csv"))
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
    cfg, a, cs = spec
    _init_triangle(cfg)
    t0 = time.time()
    rows, fold = RP.track_fixed_points(_T["tri"], a, cs)
    return rows, fold, round(time.time() - t0, 1)


def run_rossler_fixed_points(cfg, out: OutputDir, workers, smoke):
    """The mixture's own fixed points on a window (``grid``), tracked column by column downwards in c (continuation), for the RC's
    own Hopf curve, fold and Zero-Hopf point -- the census of the plane runs names fixed points by the target's equilibria and so
    records nothing below the target's fold. Writes fixed_points.csv (one row per fixed point and grid point), events.csv /
    events.json (per column: the Hopf points of the inner fixed point, the fold refined by bisection, the lowest c with a fixed
    point; and where Hopf and fold meet)."""
    ga, gc = cfg["grid"]["a"], cfg["grid"]["c"]
    a_vals = [round(float(a), 6) for a in np.arange(ga[0], ga[1] + 1e-9, ga[2])]
    c_vals = [round(float(c), 6) for c in np.arange(gc[0], gc[1] + 1e-9, gc[2])]
    if smoke:
        a_vals = a_vals[:: max(1, len(a_vals) // 4)][:4]
        c_vals = c_vals[:: max(1, len(c_vals) // 12)]
    _init_triangle(cfg)
    out.snapshot(
        cfg,
        {
            "reservoir": _T["tri"].res.cfg,
            "vertices": _T["tri"].vertex_rows,
            "reach": _T["tri"].reach,
            "n_columns": len(a_vals),
            "n_c": len(c_vals),
            "workers": workers,
            "smoke": smoke,
        },
    )
    print(
        f"Rossler fixed points (mixture): {len(a_vals)} columns x {len(c_vals)} values of c, {workers} workers",
        flush=True,
    )
    t0 = time.time()
    rows, events = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_triangle, initargs=(cfg,)) as ex:
        for a, (rr, fold, sec) in zip(a_vals, ex.map(_job_fixed_points, [(cfg, a, c_vals) for a in a_vals])):
            rows += rr
            ev = RP.column_events(rr, c_vals, fold)
            ev["seconds"] = sec
            events.append(ev)
            inner = "" if fold is None else f" (inner |pair| there {fold['inner_pair_mod']:.4f})"
            print(
                f"  a={a:.3f}: Hopf {ev['hopf']}, fold {ev['fold']}{inner}, lowest c with a fixed point {ev['lowest_c']} ({ev['n_at_lowest']} there) [{sec} s]",
                flush=True,
            )
    zh, how = RP.zero_hopf_of(events)
    out.write_csv("fixed_points.csv", rows)
    out.write_csv("events.csv", events)
    out.write_json(
        "events.json",
        {
            "columns": events,
            "zero_hopf": zh,
            "zero_hopf_how": how,
            "grid": cfg["grid"],
            "seconds": round(time.time() - t0, 1),
        },
    )
    print(
        f"== Zero-Hopf point of the mixture (Hopf meets fold): {zh} ({how}); {len(rows)} fixed points; done in {time.time() - t0:.0f} s"
    )


KINDS = {
    "rossler_plane": run_rossler_plane,
    "rossler_sections": run_rossler_sections,
    "rossler_curves": run_rossler_curves,
    "rossler_fixed_points": run_rossler_fixed_points,
}
