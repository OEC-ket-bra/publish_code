"""The line between two samples: the mixture of two single models swept along rho(s) = rho_A + s (rho_B - rho_A), and its events.

At every grid point the loop ``(1 - s) Phi_A + s Phi_B`` is measured the same way (:func:`measure_point`): a batched rollout
from 4 starts (2 from each model's records) with the windows (6000 steps, the last 4500 read), lambda_1 of every start over
4000 steps, the reading of every tail (:func:`rcbif.lorenz_x.label_tail`), the fixed points by Newton from the equilibrium
seeds and two end states, and the three moving eigenvalues of A + W_in W_out(s). With ``detail`` the point also carries the first
three Lyapunov exponents of every start, the |x| maxima on the invariant set each start reached (not the transient's), and
the target at that rho (its maxima and, on a coarser grid, its exponents) -- what the bifurcation figure draws.

The sweep (:func:`sweep_pair`) walks away from the samples: down from rho_A and up from rho_A, and stops a direction at the
first grid point outside [rho_A, rho_B] where every start diverged (nothing beyond is computed).

Events (:func:`events`), one number each so that no pair is hand-picked: the Hopf points of the loop's C+ and C- (the tracked
fixed point's complex pair through |mu| = 1), the end of chaos going down from rho_A (the lowest grid point at which ANY start
is still chaotic; the next grid point down has none), the chaos onset and the upper limit of the majority label, the return
map at the shape points, and the interior failures between the samples.
"""

from __future__ import annotations

import numpy as np

from rcbif import lorenz_x as L
from rcbif.mixing import Loop
from rcbif.preshape import drive_states

SHAPE_RHOS = (26.0, 28.0)      # where the loop's return map is compared with the target's


# ---------------------------------------------------------------------------------------------------- starts and the target
def starts_of(res, rho, rec):
    """Two reservoir states from the model's own records: a third and two thirds into the attractor record, or the training start of
    each transient of the mirror pair."""
    warm, rows, warm_t = rec["warm_attractor"], rec["rows"], rec["warm_transient"]
    if L.attractor_regime(rho):
        x = L.attractor_record(rho, warm + rows)[:, 0]; st = drive_states(res, x)
        return [st[warm + rows // 3], st[warm + 2 * rows // 3]]
    out = []
    for ic in L.mirror_pair_ics():
        x = L.trajectory(rho, ic, warm_t + 10)[:, 0]; out.append(drive_states(res, x)[warm_t])
    return out


def truth_shape(rho, n=20000, total_tu=1000.0):
    """The target's |x| maxima over 400 tu of the attractor at rho (after the transient) and its lambda_1 (``total_tu``)."""
    traj = L.attractor_record(rho, n); return {"xmax": L.xmax_series(traj[:, 0]).tolist(), "lambda1": L.true_lyapunov(rho, traj[-1], total_tu=total_tu)[0]}


def truth_at(rho, n=6000, lyap=True, total_tu=1000.0):
    """The target at rho: an x series (the attractor after 400 tu, or the transient from (1, 1, 1)), the |x| maxima of the invariant
    set the orbit from (1, 1, 1) reaches (the attractor's maxima over the record, or the single value |x| of C+-), and its three
    Lyapunov exponents: the Benettin routine over ``total_tu`` on the attractor (only when ``lyap``), the real parts of the
    eigenvalues of J(C+-) (J(0) below the pitchfork) at an equilibrium."""
    rec = L.attractor_record(rho, n)
    if np.ptp(rec[-1000:, 0]) >= 1e-2:
        return {"x": rec[-4500:, 0], "kind": "attractor", "xmax": L.xmax_series(rec[:, 0]), "les": L.true_lyapunov(rho, rec[-1], total_tu=total_tu) if lyap else None}
    x = L.trajectory(rho, L.IC, n)[:, 0]; ev = np.linalg.eigvals(L.jac(L.c_pm(rho)[0], rho)) if rho > 1.0 else np.linalg.eigvals(L.jac(np.zeros(3), rho))
    return {"x": x, "kind": "transient", "xmax": np.array([abs(rec[-1, 0])]), "les": sorted((float(v) for v in ev.real), reverse=True)}


# ------------------------------------------------------------------------------------------------------- one grid point
def invariant_maxima(loop, label, tail, final_state):
    """|x| maxima on the invariant set the start has reached (not the maxima of the transient): the fixed point's |x| (Newton from
    the end state; the end value if Newton fails) for 'fixed point', the maxima over the whole tail for 'chaotic' / 'torus', the
    maxima of the last third of the tail for 'period-k' / 'unresolved', nothing for 'diverged' / 'saturated'."""
    tail = np.asarray(tail, float).ravel()
    if label == "fixed point":
        s, ok, _ = loop.newton(final_state); return np.array([abs(float((s @ loop.w_outT)[0])) if ok else abs(tail[-1])])
    if label in ("chaotic", "torus"):
        return L.xmax_series(tail)
    if label.startswith("period") or label == "unresolved":
        return L.xmax_series(tail[-(tail.size // 3):])
    return np.zeros(0)


def fp_entry(f, rho):
    mu = np.asarray(f["multipliers"])[:3]; mp = mu[np.abs(mu.imag) > 1e-9]
    return {"x": f["x"], "eq": L.which_equilibrium(f["x"], rho, tol_rel=0.15), "stable": f["stable"], "saturation": f["saturation"],
            "pair": [float(abs(mp[0])), float(abs(np.angle(mp[0])))] if mp.size else None, "mods": [float(v) for v in np.abs(mu)]}


def c_pm_of(fps, rho):
    """The loop's fixed points that stand for C+ and C- (within 15 % of the target's x; the nearest when several): [(x, stable)]."""
    out = []
    for eq, e in zip(("C+", "C-"), L.c_pm(rho)):
        cand = [(f["x"], f["stable"]) for f in fps if f["eq"] == eq]
        if cand:
            out.append(min(cand, key=lambda v: abs(v[0] - e[0])))
    return out


def measure_point(res, WA, WB, rA, rB, rho, starts, reach, gate, windows, truth_shapes=None, detail=False, truth_lyap=False,
                  truth_tu=1000.0, listen_steps=L.WARM_ATTR):
    """The loop (1 - s) Phi_A + s Phi_B at rho(s) = rho, measured from ``starts`` (an array of reservoir states)."""
    s = (rho - rA) / (rB - rA); th = L.thresholds(gate)
    loop = Loop(res, [WA, WB], [1.0 - s, s], dt=L.DT, th=th, reach=reach, centre=0.0, le_steps=windows.le_steps, listen_steps=listen_steps)
    outs, Sf, esc = loop.rollout(starts, windows.rollout_steps, keep_from=windows.rollout_transient); lam = loop.lyap1_batch(Sf, windows.le_steps)
    labels = ["diverged" if esc[k] else L.label_tail(loop, outs[:, k], Sf[k], exponents=[float(lam[k]) if np.isfinite(lam[k]) else float("nan"), float("nan"), float("nan")])["label"]
              for k in range(starts.shape[0])]
    seeds = loop.equilibrium_seeds(L.equilibrium_xs(rho)) + [Sf[k] for k in range(starts.shape[0]) if not esc[k]][:2]
    fps = [fp_entry(f, rho) for f in loop.fixed_points(seeds)]
    me = res.moving_eigs((1.0 - s) * WA + s * WB)      # the root locus: the three moving eigenvalues of A + W_in W_out(s)
    row = {"rho": float(rho), "s": float(s), "labels": labels, "lambda1": [float(v) if np.isfinite(v) else None for v in lam], "fixed_points": fps,
           "moving_eigs": [[float(v.real), float(v.imag)] for v in me]}
    if truth_shapes:
        xm_all = [L.xmax_series(outs[:, k]) for k, lab in enumerate(labels) if lab == "chaotic"]
        for key, tsh in truth_shapes.items():
            if xm_all and abs(rho - float(key)) < 1e-9:
                d, cov = L.tent_distance(np.concatenate(xm_all), np.asarray(tsh["xmax"], float)); row["tent" + key] = [d, cov]
    if detail:
        row["xmax"] = [invariant_maxima(loop, labels[k], outs[:, k], Sf[k]) if not esc[k] and np.all(np.isfinite(outs[:, k])) else np.zeros(0) for k in range(starts.shape[0])]
        row["les"] = np.array([loop.lyapunov(Sf[k], windows.le_steps, 3) if not esc[k] else [np.nan] * 3 for k in range(starts.shape[0])])
        row["outs"] = outs; row["truth"] = truth_at(rho, lyap=truth_lyap, total_tu=truth_tu)
    return row


# ------------------------------------------------------------------------------------------------------------ the sweep
def sweep_order(grid, rA):
    """The grid split into the downward walk from rho_A (descending) and the upward walk above it (ascending)."""
    g = np.asarray(grid, float)
    return sorted(g[g <= rA + 1e-9], reverse=True), sorted(g[g > rA + 1e-9])


def sweep_pair(grid, rA, rB, point, mapper=None, batch=1, stop=True):
    """Measure ``point(rho)`` on the grid, walking away from the samples (down from rho_A, then up), ``batch`` points at a time
    through ``mapper`` (``map`` when None); a walk stops at the first grid point outside [rho_A, rho_B] where every start
    diverged, and the points beyond it are dropped. Returns the rows sorted by rho."""
    mapper = map if mapper is None else mapper; rows = {}
    down, up = sweep_order(grid, rA)
    for walk, outside in ((down, lambda r: r < rA - 1e-9), (up, lambda r: r > rB + 1e-9)):
        i = 0
        while i < len(walk):
            chunk = walk[i: i + max(1, int(batch))]; got = list(mapper(point, chunk)); halt = None
            for rho, row in zip(chunk, got):
                rows[rho] = row
                if stop and halt is None and outside(rho) and all(lab == "diverged" for lab in row["labels"]):
                    halt = rho
            if halt is not None:
                for rho in chunk:
                    if (rho < halt - 1e-9) if walk is down else (rho > halt + 1e-9):
                        rows.pop(rho, None)
                break
            i += len(chunk)
    return [rows[r] for r in sorted(rows)]


# ------------------------------------------------------------------------------------------------------------- events
def track(rows, eq):
    """(rho, |complex pair|, stable) of the loop's fixed point at C+ (or C-): the one nearest to the target's equilibrium at each rho."""
    out = []
    for r in rows:
        cp, cm = L.c_pm(r["rho"]); e = cp if eq == "C+" else cm
        cand = [f for f in r["fixed_points"] if f["eq"] == eq and f["pair"]]
        if cand:
            f = min(cand, key=lambda f: abs(f["x"] - e[0])); out.append((r["rho"], f["pair"][0], f["stable"]))
    return out


def hopf_points(rows, max_gap=1.01):
    """Where the tracked C+ / C- complex pair crosses |mu| = 1 (linear interpolation between neighbouring grid points)."""
    res = {}
    for eq in ("C+", "C-"):
        tr = track(rows, eq); res[eq] = []
        for (r0, m0, _), (r1, m1, _) in zip(tr[:-1], tr[1:]):
            if (m0 - 1.0) * (m1 - 1.0) < 0 and r1 - r0 < max_gap:
                res[eq].append(round(r0 + (1.0 - m0) * (r1 - r0) / (m1 - m0), 3))
    return res


def majority(labels):
    return max(set(labels), key=labels.count) if labels else "none"


def nearest_or_none(vals, target=L.RHO_HOPF):
    return min(vals, key=lambda v: abs(v - target)) if vals else None


def category(rA, rB):
    if rB < L.RHO_ATTR:
        return "pre-chaos"
    if rA >= L.RHO_ATTR:
        return "chaos"
    return "mixed"


def end_of_chaos(rows, rA):
    """Going down from rho_A: the lowest grid point at which any start is still chaotic (the run of grid points with at least one
    chaotic start that contains rho_A), and the first grid point below it with no chaotic start (None when the grid ends first)."""
    anyc = {r["rho"]: "chaotic" in r["labels"] for r in rows}; end = None; below = None
    for rho in sorted((v for v in anyc if v <= rA + 1e-9), reverse=True):
        if not anyc[rho]:
            below = rho
            break
        end = rho
    return end, below


def events(rows, rA, rB, shape_rhos=SHAPE_RHOS):
    hop = hopf_points(rows); ev = {"hopf_C+": hop["C+"], "hopf_C-": hop["C-"]}
    maj = [(r["rho"], r["labels"].count("chaotic") > len(r["labels"]) / 2) for r in rows]
    onset = None
    for i in range(len(maj) - 2):
        if maj[i][0] >= 16.0 and maj[i][1] and maj[i + 1][1] and maj[i + 2][1]:
            onset = maj[i][0]; break
    ev["chaos_onset"] = onset
    top = None; lo = max(rB, 25.0)
    for r, c in maj:
        if r > lo and not c:
            top = r; break
    ev["upper_limit"] = top
    ev["end_of_chaos"], ev["chaos_free_below"] = end_of_chaos(rows, rA)
    for rho in shape_rhos:
        key = f"{rho:g}"; rr = next((r for r in rows if abs(r["rho"] - rho) < 1e-9), None)
        if rr and rr.get("tent" + key) and rr["labels"].count("chaotic") >= 2:
            ev["tent" + key] = rr["tent" + key]; ev["lambda1_" + key] = float(np.nanmedian([v for v, lab in zip(rr["lambda1"], rr["labels"]) if lab == "chaotic" and v is not None]))
    cat = category(rA, rB); want = {"pre-chaos": "fixed point", "chaos": "chaotic"}.get(cat)
    inner = [r for r in rows if rA < r["rho"] < rB]
    ev["category"] = cat; ev["interior_points"] = len(inner); ev["interior_failures"] = (sum(1 for r in inner if majority(r["labels"]) != want) if want else None)
    ev["computed_range"] = [rows[0]["rho"], rows[-1]["rho"]] if rows else None
    ev["majority"] = [[r["rho"], majority(r["labels"])] for r in rows]
    return ev
