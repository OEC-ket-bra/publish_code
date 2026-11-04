"""The line between two samples: the mixture of two single models swept along rho(s) = rho_A + s (rho_B - rho_A), and its events.

At every grid point the loop ``(1 - s) Phi_A + s Phi_B`` is measured by the one procedure of the repository
(:func:`rcbif.sweep.measure_point`): Newton for the fixed points from the equilibrium seeds, a batched rollout from the
training starts and from the unstable directions of every fixed point, the grouping of the tails into attractors, the
reading of each (settling, extensions, Lyapunov exponents, the classifier on the maxima of x) and their ranking -- rank 1
is the most complex attractor reached from the data, the others coexist with it. The grid point's label is the rank-1
label. With ``detail`` the point also carries the |x| maxima on each attractor, its representative orbit, and the target
at that rho (its maxima and, on a coarser grid, its exponents) -- what the bifurcation figure draws.

The sweep (:func:`sweep_pair`) walks away from the samples: down from rho_A and up from rho_A, and can stop a direction at
the first grid point outside [rho_A, rho_B] where nothing bounded is left (every orbit diverged).

Events (:func:`events`), one number each so that no pair is hand-picked: the Hopf points of the loop's C+ and C- (the tracked
fixed point's complex pair through |mu| = 1), the end of chaos going down from rho_A (the lowest grid point at which a
chaotic attractor still exists, rank 1 or coexisting; the next grid point down has none), the chaos onset and the upper
limit of the rank-1 label, the return map at the shape points, and the interior failures between the samples.
"""

from __future__ import annotations

import numpy as np

from rcbif import lorenz_x as L
from rcbif import sweep
from rcbif.mixing import Loop
from rcbif.preshape import drive_states

SHAPE_RHOS = (26.0, 28.0)      # where the loop's return map is compared with the target's
LONG_TAIL = 20000              # steps (400 tu) of the rank-1 attractor read for its return map (the length the target's maxima come from)
N_STARTS = 8                   # training starts of the rollout: evenly spaced rows of the two models' training states


# ---------------------------------------------------------------------------------------------------- starts and the target
def training_starts(states_a, states_b, n=N_STARTS):
    """``n`` reservoir states evenly spaced over the two models' training states (stacked): the rollout's training starts."""
    S = np.vstack([np.asarray(states_a, float), np.asarray(states_b, float)])
    return S[np.linspace(0, S.shape[0] - 1, n).astype(int)]


def record_states(res, rho, rec):
    """The training states of the model at rho, recomputed from its own records (the attractor record after the warm-up, or
    the transients of the mirror pair after theirs)."""
    warm, rows, warm_t = rec["warm_attractor"], rec["rows"], rec["warm_transient"]
    if L.attractor_regime(rho):
        x = L.attractor_record(rho, warm + rows)[:, 0]; return drive_states(res, x)[warm: warm + rows]
    out = []
    for ic in L.mirror_pair_ics():
        x = L.trajectory(rho, ic, warm_t + rows)[:, 0]; out.append(drive_states(res, x)[warm_t: warm_t + rows])
    return np.vstack(out)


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
def invariant_maxima(label, tail, fp_x=None):
    """|x| maxima on an attractor from its representative tail (the tail read by the procedure, after any extension): the fixed
    point's |x| for 'fixed point', the maxima over the whole tail for 'chaotic' / 'torus', the maxima of the last third of the
    tail for 'period-k' / 'unresolved'."""
    tail = np.asarray(tail, float).ravel()
    if label == "fixed point":
        return np.array([abs(float(fp_x)) if fp_x is not None else abs(tail[-1])])
    if label in ("chaotic", "torus"):
        return L.xmax_series(tail)
    return L.xmax_series(tail[-(tail.size // 3):])


def fp_entry(f):
    """A fixed point of the census as a row: x, which equilibrium it stands for (the census's name), stability, multipliers."""
    mu = np.asarray(f["multipliers"]); mu = mu[np.argsort(-np.abs(mu))][:3]; mp = mu[np.abs(mu.imag) > 1e-9]
    return {"x": float(np.atleast_1d(f["readout"])[0]), "eq": f["class"], "stable": bool(f["stable"]), "saturation": float(f["saturation"]),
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
                  truth_tu=1000.0, listen_steps=L.WARM_ATTR, previous=(), transient_steps=0, detail_truth=True):
    """The loop (1 - s) Phi_A + s Phi_B at rho(s) = rho, measured from the training ``starts`` by :func:`rcbif.sweep.measure_point`;
    ``transient_steps`` > 0 tests every chaotic attractor for a long transient (a 'transient chaos' is not an attractor: it is reported
    under ``transients``, with the time each tested orbit took to leave it). ``detail`` keeps the orbits and maxima the figures draw,
    with the target at rho unless ``detail_truth`` is False (a caller that computes it once for many loops)."""
    s = (rho - rA) / (rB - rA); th = L.thresholds(gate)
    loop = Loop(res, [WA, WB], [1.0 - s, s], dt=L.DT, th=th, reach=reach, centre=0.0, le_steps=windows.le_steps, listen_steps=listen_steps)
    namer = lambda readout, others: L.which_equilibrium(float(np.atleast_1d(readout)[0]), rho, tol_rel=0.15)  # noqa: E731
    out = sweep.measure_point(loop, 1.0, np.asarray(starts, float), windows, th, L.CHANNEL, previous_fixed_points=previous,
                              target_equilibria=[np.array([x]) for x in L.equilibrium_xs(rho)], namer=namer, keep_tails=2, transient_steps=transient_steps)
    point, atts, fps, tails = out["point"], out["attractors"], out["fixed_points"], out["tails"]
    fp_rows = [fp_entry(f) for f in fps]
    row = {"rho": float(rho), "s": float(s), "label": point["rank1_label"], "n_starts": point["n_starts"], "n_diverged": point["n_diverged"],
           "n_saturated": point["n_saturated"], "n_attractors": point["n_attractors"],
           "attractors": [{"rank": k + 1, "label": a["label"], "lambda1": a.get("lambda1"), "lambda2": a.get("lambda2"), "lambda3": a.get("lambda3"),
                           "period": a.get("period"), "n_orbits": a.get("n_orbits"), "started_from": a.get("started_from"), "n_extensions": a.get("n_extensions"),
                           "fixed_point_class": a.get("fixed_point_class"), "amplitude": a.get("amplitude"), "landed_from_transient": bool(a.get("landed_from_transient", False)),
                           "transient_checked_tu": a.get("transient_checked_tu")} for k, a in enumerate(atts)],
           "transients": [{"lambda1": t.get("lambda1"), "n_orbits": t.get("n_orbits"), "started_from": t.get("started_from"), "lands_on": t.get("lands_on"),
                           "lifetimes": t.get("lifetimes"), "amplitude": t.get("amplitude")} for t in out["transients"]],
           "fixed_points": fp_rows, "moving_eigs": [[float(v.real), float(v.imag)] for v in res.moving_eigs((1.0 - s) * WA + s * WB)]}
    row["labels"] = [a["label"] for a in row["attractors"]] or [row["label"]]       # every attractor's label (rank order; transients excluded)
    if detail and out["transient_tails"]:
        row["transient_xmax"] = [L.xmax_series(t[:, 0]) for t in out["transient_tails"][:1]]; row["transient_tail"] = out["transient_tails"][0][:, 0]
    if truth_shapes and atts and atts[0]["label"] == "chaotic":
        for key, tsh in truth_shapes.items():
            if abs(rho - float(key)) < 1e-9:          # the return map of the rank-1 attractor over a long rollout from where its reading left it
                outs, _, esc = loop.rollout_escaping(np.asarray(atts[0]["end_state"], float)[None, :], LONG_TAIL)
                d, cov = L.tent_distance(L.xmax_series(outs[:, 0]), np.asarray(tsh["xmax"], float)) if not esc[0] else (float("nan"), 0.0); row["tent" + key] = [d, cov]
    if detail:
        xm = []
        for k, a in enumerate(atts[:2]):
            fp_x = None
            if a["label"] == "fixed point":
                near = [f for f in fp_rows if f["eq"] == a.get("fixed_point_class")]; fp_x = min((f["x"] for f in near), key=lambda x: abs(x - tails[k][-1, 0]), default=None)
            xm.append(invariant_maxima(a["label"], tails[k][:, 0], fp_x))
        row["xmax"] = xm; row["tails"] = [t[:, 0] for t in tails]
        if detail_truth:
            row["truth"] = truth_at(rho, lyap=truth_lyap, total_tu=truth_tu)
    return row


# ------------------------------------------------------------------------------------------------------------ the sweep
def sweep_order(grid, rA):
    """The grid split into the downward walk from rho_A (descending) and the upward walk above it (ascending)."""
    g = np.asarray(grid, float)
    return sorted(g[g <= rA + 1e-9], reverse=True), sorted(g[g > rA + 1e-9])


def _nothing_bounded(row):
    return row["n_attractors"] == 0 and row["n_diverged"] > 0 and row["n_saturated"] == 0


def sweep_pair(grid, rA, rB, point, mapper=None, batch=1, stop=True):
    """Measure ``point(rho)`` on the grid, walking away from the samples (down from rho_A, then up), ``batch`` points at a time
    through ``mapper`` (``map`` when None); a walk stops at the first grid point outside [rho_A, rho_B] where every orbit
    diverged (no bounded attractor left), and the points beyond it are dropped. Returns the rows sorted by rho."""
    mapper = map if mapper is None else mapper; rows = {}
    down, up = sweep_order(grid, rA)
    for walk, outside in ((down, lambda r: r < rA - 1e-9), (up, lambda r: r > rB + 1e-9)):
        i = 0
        while i < len(walk):
            chunk = walk[i: i + max(1, int(batch))]; got = list(mapper(point, chunk)); halt = None
            for rho, row in zip(chunk, got):
                rows[rho] = row
                if stop and halt is None and outside(rho) and _nothing_bounded(row):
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


def nearest_or_none(vals, target=L.RHO_HOPF):
    return min(vals, key=lambda v: abs(v - target)) if vals else None


def category(rA, rB):
    if rB < L.RHO_ATTR:
        return "pre-chaos"
    if rA >= L.RHO_ATTR:
        return "chaos"
    return "mixed"


def end_of_chaos(rows, rA):
    """Going down from rho_A: the lowest grid point at which a chaotic attractor still exists (rank 1 or coexisting; the run of
    such grid points that contains rho_A), and the first grid point below it without one (None when the grid ends first)."""
    anyc = {r["rho"]: "chaotic" in r["labels"] for r in rows}; end = None; below = None
    for rho in sorted((v for v in anyc if v <= rA + 1e-9), reverse=True):
        if not anyc[rho]:
            below = rho
            break
        end = rho
    return end, below


def events(rows, rA, rB, shape_rhos=SHAPE_RHOS):
    hop = hopf_points(rows); ev = {"hopf_C+": hop["C+"], "hopf_C-": hop["C-"]}
    lab = [(r["rho"], r["label"] == "chaotic") for r in rows]
    onset = None
    for i in range(len(lab) - 2):
        if lab[i][0] >= 16.0 and lab[i][1] and lab[i + 1][1] and lab[i + 2][1]:
            onset = lab[i][0]; break
    ev["chaos_onset"] = onset
    top = None; lo = max(rB, 25.0)
    for r, c in lab:
        if r > lo and not c:
            top = r; break
    ev["upper_limit"] = top
    ev["end_of_chaos"], ev["chaos_free_below"] = end_of_chaos(rows, rA)
    tr = [(r["rho"], [v for t in r.get("transients", []) for v in (t.get("lifetimes") or []) if v is not None]) for r in rows if r.get("transients")]
    ev["transient_chaos"] = [[rho, float(np.median(lt)) if lt else None, float(np.max(lt)) if lt else None] for rho, lt in tr]   # (rho, median and longest lifetime, tu)
    for rho in shape_rhos:
        key = f"{rho:g}"; rr = next((r for r in rows if abs(r["rho"] - rho) < 1e-9), None)
        if rr and rr.get("tent" + key):
            ev["tent" + key] = rr["tent" + key]; ev["lambda1_" + key] = rr["attractors"][0]["lambda1"]
    cat = category(rA, rB); want = {"pre-chaos": "fixed point", "chaos": "chaotic"}.get(cat)
    inner = [r for r in rows if rA < r["rho"] < rB]
    ev["category"] = cat; ev["interior_points"] = len(inner); ev["interior_failures"] = (sum(1 for r in inner if r["label"] != want) if want else None)
    ev["computed_range"] = [rows[0]["rho"], rows[-1]["rho"]] if rows else None
    ev["majority"] = [[r["rho"], r["label"]] for r in rows]          # the rank-1 label per grid point (the name is kept for the route tools)
    return ev
