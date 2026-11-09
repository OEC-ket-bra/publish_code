"""Fig. 1 -- the Lorenz system fully observed (configs/lorenz_full_observe*): the kinds

* ``lorenz_full``       -- one sweep, ``method`` line (the models of two samples mixed along rho), gain (the first sample's model at
  feedback gain eps) or truth (the target along rho), every grid point read by the one procedure;
* ``lorenz_full_seeds`` -- the line and the gain over reservoir seeds (A_0 changes, and with it the eigenvectors that make W_in;
  nothing else), each seed laid out as a Fig. 1 run in outputs/<group>/s<kk>/<run>/ (not committed), and their events.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rcbif import lorenz_full as LF
from rcbif.io import OUTPUTS, REPO, OutputDir, load_config
from rcbif.reservoir import build_symmetric

_F = {}  # the reservoir and the samples' models of the current configuration, in each process


def _init_full(cfg):
    """The reservoir and the models of the samples (W_out, fit, training states, samples, solve info) for ``cfg``; the target's
    run (method truth) holds none."""
    if _F.get("key") == cfg["experiment"]:
        return
    _F.clear()
    _F["key"] = cfg["experiment"]
    if cfg["method"] == "truth":
        return
    r = cfg["reservoir"]
    res = build_symmetric(
        r["seed"],
        gain=float(cfg["input_strength"]),
        n=r["n"],
        sr=r["spectral_radius"],
        d_in=3,
        bias=r["bias"],
        selection=r["selection"],
    )
    _F["res"] = res
    _F["models"] = {float(rho): LF.train(res, float(rho)) for rho in cfg["samples"]}


def _job_full(spec):
    """One grid point: the row of points.csv (with the fixed points, the moving eigenvalues and the separatrix rows), the z maxima
    of the rank-1 attractor and its tail."""
    cfg, x = spec
    _init_full(cfg)
    t0 = time.time()
    sep = cfg.get("separatrix")
    ts = int(round(float(cfg.get("transient_check_tu", 0.0)) / LF.DT))
    if cfg["method"] == "truth":
        out = LF.measure_truth(x, separatrix=sep, transient_steps=ts)
        me = []
    elif cfg["method"] == "gain":
        res = _F["res"]
        W, _, S, T, _ = _F["models"][float(cfg["samples"][0])]
        loop = LF.single_loop(res, W, S, T)
        out = LF.measure_gain(loop, x, separatrix=sep, transient_steps=ts)
        me = res.moving_eigs(x * W)
    else:
        res = _F["res"]
        rA, rB = (float(v) for v in cfg["samples"])
        WA, _, SA, TA, _ = _F["models"][rA]
        WB, _, SB, TB, _ = _F["models"][rB]
        T = np.vstack([TA, TB])
        S = np.vstack([SA, SB])
        out = LF.measure_line(
            res,
            WA,
            WB,
            rA,
            rB,
            x,
            S[LF.even_rows(S.shape[0])],
            max(LF.reach_of(TA), LF.reach_of(TB)),
            T,
            separatrix=sep,
            transient_steps=ts,
        )
        s_ = (x - rA) / (rB - rA)
        me = res.moving_eigs((1.0 - s_) * WA + s_ * WB)
    row, sec, tail = LF.point_row(out, x)
    row["moving_eigs"] = [complex(v) for v in me]
    row["seconds"] = round(time.time() - t0, 1)
    row["separatrix"] = [dict(r, x=float(x)) for r in out.get("separatrix", [])]
    return row, np.asarray(sec, np.float32), (None if tail is None else np.asarray(tail, np.float32))


def run_lorenz_full(cfg, out: OutputDir, workers, smoke):
    """Lorenz fully observed along one axis: ``method`` line (the two samples' models mixed along rho), gain (the first sample's
    model at feedback gain eps) or truth (the target along rho); every point read by the one procedure. Writes points.csv,
    fixed_points.csv, maxima.csv (z maxima of the rank-1 attractor), root_locus.csv, events.json, separatrix.csv; for the line and
    the gain spectrum.csv (the reservoir's eigenvalues, flagged where the closed loop moves them; for the random input layer, which
    moves them all, the closed loop's eigenvalues at each sample's model, flagged outside the disc of A_0 -- root_locus.csv then
    holds, at every point, the eigenvalues outside that disc, and events.json their fewest and most) and records.csv (the records
    of the samples, the warm-up rows flagged); raw/tails.npz (the rank-1 attractor's orbit at every grid point)."""
    g = cfg["grid"]
    xs = np.round(np.arange(g["lo"], g["hi"] + 1e-9, g["step"]), 6)
    if smoke:
        xs = xs[:: max(1, len(xs) // 10)][:10]
    _init_full(cfg)
    truth = cfg["method"] == "truth"
    extra = {
        "lambda1_gate": LF.LAMBDA1_GATE,
        "windows": LF.WINDOWS.__dict__,
        "record": LF.RECORD,
        "starts": LF.STARTS,
        "dt": LF.DT,
        "transient_steps": int(round(float(cfg.get("transient_check_tu", 0.0)) / LF.DT)),
        "n_points": len(xs),
        "workers": workers,
        "smoke": smoke,
    }
    checks = {}
    if not truth:
        res = _F["res"]
        checks = {
            f"{rho:g}": {"fit": m[1], "reach": LF.reach_of(m[3]), "readout": m[4]} for rho, m in _F["models"].items()
        }
        extra.update(reservoir=res.cfg, checks=checks)
    out.snapshot(cfg, extra)
    print(
        f"Lorenz, full observation, {cfg['method']}: {len(xs)} points ({xs[0]:g}..{xs[-1]:g})"
        + ("" if truth else f", samples {cfg['samples']}, input strength {cfg['input_strength']}, fits {checks}"),
        flush=True,
    )
    t0 = time.time()
    rows, secs, tails = [], {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_full, initargs=(cfg,)) as ex:
        for k, (row, sec, tail) in enumerate(ex.map(_job_full, [(cfg, float(x)) for x in xs], chunksize=1)):
            rows.append(row)
            secs[f"sec_{k:05d}"] = sec
            if tail is not None:
                tails[f"tail_{k:05d}"] = tail
    ev = LF.full_events(rows)
    ev["seconds"] = round(time.time() - t0, 1)
    random_layer = not truth and res.cfg.get("selection") == "random"
    if random_layer:  # how many eigenvalues training puts outside the disc of A_0
        n_moved = [len(r["moving_eigs"]) for r in rows]
        ev["moved_count"] = [min(n_moved), max(n_moved)]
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
    out.write_json("events.json", ev)
    np.savez_compressed(out.raw / "tails.npz", x=xs, **tails)
    out.write_csv("separatrix.csv", [b for r in rows for b in r.get("separatrix", [])])
    if random_layer:  # no eigenvalue of A stays put: the closed loop's whole spectrum at each sample's model
        disc = float(np.max(np.abs(res.lam0))) * (1.0 + 1e-6)
        out.write_csv(
            "spectrum.csv",
            [
                {
                    "re": float(v.real),
                    "im": float(v.imag),
                    "moved_by_training": bool(abs(v) > disc),
                    "model": f"{rho:g}",
                }
                for rho in cfg["samples"]
                for v in np.linalg.eigvals(res.a + res.w_in @ _F["models"][float(rho)][0])
            ],
        )
    elif not truth:  # the reservoir's spectrum (flagged where the closed loop moves it)
        a_eigs = np.linalg.eigvals(res.a)
        r_eigs = np.linalg.eigvals(res.r)
        out.write_csv(
            "spectrum.csv",
            [
                {"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(np.min(np.abs(r_eigs - v)) < 1e-8)}
                for v in a_eigs
            ],
        )
    if not truth:  # the records the models were trained on
        out.write_csv(
            "records.csv",
            [
                {
                    "rho": float(rho),
                    "start": k,
                    "step": i,
                    "warm": i < LF.RECORD["warm"],
                    "x": float(u[i, 0]),
                    "y": float(u[i, 1]),
                    "z": float(u[i, 2]),
                }
                for rho in cfg["samples"]
                for k, u in enumerate(LF.records(float(rho)))
                for i in range(u.shape[0])
            ],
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
        f"events: origin unstable {ev['origin_unstable']}, pitchfork {ev['pitchfork']}, C+- from {ev['mirror_pair_from']}, homoclinic {ev['homoclinic']}, Hopf {ev['hopf']},"
        f" chaos from {ev['chaos_from']}, leaves from {ev['leaves_from']}; {ev['seconds']} s",
        flush=True,
    )
    return ev, checks


def run_lorenz_full_seeds(cfg, out: OutputDir, workers, smoke):
    """Fig. 1 over reservoir seeds: A_0 changes, and with it the eigenvectors that make W_in; nothing else. For every seed, the line
    and the gain of Fig. 1 -- the configs named by ``line`` and ``gain``, run by the same code (run_lorenz_full) on this config's
    grids, which are subsets of Fig. 1's -- each laid out as a Fig. 1 run in outputs/<group>/s<kk>/<run>/ (<run> = the name of the
    config: line, gain; line_random, gain_random for the control; not committed; the seed's figure: scripts/plot_lorenz_full.py
    --line <group>/s<kk>/line --gain <group>/s<kk>/gain). Writes seeds.csv (the events of every seed and method), seeds.json (the
    same with the label of every grid point and the readouts' solves) and summary.json (each event over the seeds)."""
    seeds = list(range(cfg["seeds"][0], cfg["seeds"][1] + 1))
    if smoke:
        seeds = seeds[:2]
    cdir = REPO / "configs"
    subs = {m: dict(load_config(cdir / f"{cfg[m]}.json"), grid=cfg["grids"][m]) for m in ("line", "gain")}
    truth = json.load(open(OUTPUTS / cfg["truth"] / "metrics" / "events.json", encoding="utf-8"))
    out.snapshot(
        cfg,
        {
            "methods": {m: {k: v for k, v in s.items() if not k.startswith("_")} for m, s in subs.items()},
            "seeds": seeds,
            "workers": workers,
            "smoke": smoke,
        },
    )
    print(
        f"Fig. 1 over {len(seeds)} seeds: line {subs['line']['grid']}, gain {subs['gain']['grid']}, {workers} workers",
        flush=True,
    )
    t0 = time.time()
    res_rows = []
    for s in seeds:
        for m, sub in subs.items():
            c = dict(
                sub,
                reservoir=dict(sub["reservoir"], seed=int(s)),
                experiment=f"{Path(out.name).parent}/s{s:02d}/{Path(cfg[m]).name}",
            )
            ev, checks = run_lorenz_full(c, OutputDir(c["experiment"]), workers, smoke)
            top = (
                1.0 if m == "gain" else max(float(v) for v in c["samples"])
            )  # where the samples sit: eps = 1 on the gain axis
            res_rows.append(
                {
                    "seed": int(s),
                    "method": m,
                    "fits": checks,
                    "events": ev,
                    "hopf_C+_above": first_above(ev["hopf_C+"], top),
                    "hopf_C-_above": first_above(ev["hopf_C-"], top),
                }
            )
            print(
                f"== seed {s:2d} {m}: origin stable {ev['origin_stable']}, loses stability {[(d['between'], d['kind'], d.get('pair_asymmetry')) for d in ev['origin_losses']]},"
                f" homoclinic {ev['homoclinic'][:2]}, Hopf C+ {ev['hopf_C+']} C- {ev['hopf_C-']}, chaos from {ev['chaos_from']}, leaves from {ev['leaves_from']}",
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

    def count(ev, lab):
        return sum(1 for _, q in ev["labels"] if q == lab)

    out.write_csv(
        "seeds.csv",
        [
            {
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
                "homoclinic": np.asarray(r["events"]["homoclinic"][0] if r["events"]["homoclinic"] else [], float),
                "n_homoclinic_flips": len(r["events"]["homoclinic"]),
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
                **(
                    {"moved_count": np.asarray(r["events"]["moved_count"], float)}
                    if "moved_count" in r["events"]
                    else {}
                ),
                "seconds": r["events"]["seconds"],
            }
            for r in res_rows
        ],
    )
    summ = {"seeds": seeds, "seconds": round(time.time() - t0, 1)}
    getters = (
        ("origin_unstable", lambda r: r["events"]["origin_unstable"]),
        ("pitchfork", lambda r: r["events"]["pitchfork"]),
        ("pitchfork_asymmetry", lambda r: r["events"]["pitchfork_asymmetry"]),
        ("homoclinic_first_flip", lambda r: r["events"]["homoclinic"][0][1] if r["events"]["homoclinic"] else None),
        ("hopf_C+_above", lambda r: r["hopf_C+_above"]),
        ("hopf_C-_above", lambda r: r["hopf_C-_above"]),
        ("chaos_from", lambda r: r["events"]["chaos_from"]),
        ("leaves_from", lambda r: r["events"]["leaves_from"]),
    )
    for m in subs:
        rr = [r for r in res_rows if r["method"] == m]
        summ[m] = {"origin_never_stable": sum(1 for r in rr if not r["events"]["origin_stable"])}
        summ[m]["first_origin_loss_kind"] = {
            r["seed"]: (r["events"]["origin_losses"][0]["kind"] if r["events"]["origin_losses"] else None) for r in rr
        }
        for key, get in getters:
            v = {r["seed"]: get(r) for r in rr}
            f = [x for x in v.values() if x is not None]
            summ[m][key] = {
                "found": len(f),
                "of": len(rr),
                "median": float(np.median(f)) if f else None,
                "min": min(f) if f else None,
                "max": max(f) if f else None,
                "by_seed": v,
            }
        print(
            f"== {m}: origin never stable {summ[m]['origin_never_stable']}/{len(rr)}; "
            + "; ".join(
                f"{k} {d['found']}/{d['of']} median {d['median']} [{d['min']}, {d['max']}]"
                for k, d in summ[m].items()
                if isinstance(d, dict) and "found" in d
            ),
            flush=True,
        )
    out.write_json("summary.json", summ)
    print(f"done in {summ['seconds']} s", flush=True)


def first_above(xs, x0):
    """The first of the crossings ``xs`` above ``x0`` (the samples' end of the sweep), or None."""
    return next((x for x in sorted(xs) if x > x0), None)


KINDS = {"lorenz_full": run_lorenz_full, "lorenz_full_seeds": run_lorenz_full_seeds}
