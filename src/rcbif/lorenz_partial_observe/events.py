"""Fig. 3, the events of a sweep and the class of its route.

Events (:func:`events`), one number each so that no run is hand-picked: the Hopf points of the loop's C+ and C- (the tracked
fixed point's complex pair through |mu| = 1), the end of chaos going down from rho_A (the lowest grid point at which a chaotic
attractor still exists, rank 1 or coexisting; the next grid point down has none), the upper limit of the rank-1 label, and the
return map at the shape points.

The route (:func:`route_class`): the rank-1 labels along decreasing rho(s) against the target's route -- chaotic down to its end
of chaos (24.06), the subcritical Hopf of C+- (24.74), stable C+- below (then the homoclinic explosion at 13.93 and the pitchfork
at 1 concern the fixed points' basins and existence, not the rank-1 label).
"""

from __future__ import annotations

from rcbif.analysis import unit_crossings
from rcbif.lorenz_partial_observe.setup import Setup


def track(setup: Setup, rows, eq):
    """(rho, |complex pair|, stable) of the loop's fixed point at C+ (or C-): the one nearest to the target's equilibrium at each rho."""
    out = []
    for r in rows:
        e = setup.equilibria(r["rho"])[eq]
        cand = [f for f in r["fixed_points"] if f["eq"] == eq and f["pair"]]
        if cand:
            f = min(cand, key=lambda f: abs(f["x"] - e[0]))
            out.append((r["rho"], f["pair"][0], f["stable"]))
    return out


def hopf_points(setup: Setup, rows):
    """Where the tracked C+ / C- complex pair crosses |mu| = 1, between neighbouring grid points (:func:`rcbif.analysis.unit_crossings`)."""
    step = min((b["rho"] - a["rho"] for a, b in zip(rows[:-1], rows[1:])), default=0.0)  # the grid's step
    return {
        eq: [round(x, 3) for x in unit_crossings([(rho, mod) for rho, mod, _ in track(setup, rows, eq)], step)]
        for eq in ("C+", "C-")
    }


def end_of_chaos(rows, rA):
    """Going down from rho_A: the lowest grid point at which a chaotic attractor still exists (rank 1 or coexisting; the run of
    such grid points that contains rho_A), and the first grid point below it without one (None when the grid ends first)."""
    anyc = {r["rho"]: "chaotic" in r["labels"] for r in rows}
    end = None
    below = None
    for rho in sorted((v for v in anyc if v <= rA + 1e-9), reverse=True):
        if not anyc[rho]:
            below = rho
            break
        end = rho
    return end, below


def events(setup: Setup, rows, rA, rB, shape_rhos):
    """The events of a sweep: the Hopf points of the loop's C+ and C- (:func:`hopf_points`), the end of chaos going down from
    rho_A (:func:`end_of_chaos`), the upper limit (the first grid point above rho_B whose rank-1 label is not chaotic), the
    return map of the rank-1 attractor against the target's at the ``shape_rhos`` (distance and coverage, with its lambda_1),
    the range of rho the sweep covers, and the rank-1 label of every grid point."""
    hop = hopf_points(setup, rows)
    ev = {"hopf_C+": hop["C+"], "hopf_C-": hop["C-"]}
    ev["upper_limit"] = next((r["rho"] for r in rows if r["rho"] > rB and r["label"] != "chaotic"), None)
    ev["end_of_chaos"], ev["chaos_free_below"] = end_of_chaos(rows, rA)
    for rho in shape_rhos:
        key = f"{rho:g}"
        rr = next((r for r in rows if abs(r["rho"] - rho) < 1e-9), None)
        if rr and rr.get("tent" + key):
            ev["tent" + key] = rr["tent" + key]
            ev["lambda1_" + key] = rr["attractors"][0]["lambda1"]
    ev["computed_range"] = [rows[0]["rho"], rows[-1]["rho"]] if rows else None
    ev["labels"] = [[r["rho"], r["label"]] for r in rows]
    return ev


def segments(labels):
    """Run-length encoding of the rank-1 label along DECREASING rho(s): [label, from (high), to (low)]."""
    segs = []
    for rho, m in sorted(labels, key=lambda v: -v[0]):
        if segs and segs[-1][0] == m:
            segs[-1][2] = rho
        else:
            segs.append([m, rho, rho])
    return segs


def route_string(segs):
    return " -> ".join(f"{m} {hi:g}" + (f"-{lo:g}" if lo != hi else "") for m, hi, lo in segs)


def route_class(ev, rA, rB, target_end, target_hopf, chaos_end_tol):
    """The DOWNWARD route from rho_B against the target's (chaotic down to ``target_end``, a fixed point -- C+- -- below); what
    happens above rho_B (the upward extrapolation) is reported separately as the upper limit. Flags: chaos_down = the rank-1 label
    is chaotic at every grid point of [rho_A, rho_B] (no interior failure); end_of_chaos = the end of chaos going down (the lowest
    grid point at which a chaotic attractor still exists, rank 1 or coexisting; the target's ``target_end``, allowed within
    ``chaos_end_tol``); below = the rank-1 label at the first grid point below it. Recorded, not used by the class: the Hopf points
    of the model's C+ and C- nearest the target's ``target_hopf`` (hp, hm) and how far (in rho) the fixed-point label runs down
    from that grid point without a break (band). Classes: A the chaos between the training points, ending within tolerance of the target's
    end, and a fixed point right below it (the target's route); C the chaos ends within tolerance but hands over to something else
    (a periodic orbit, divergence); C1 the chaos does not end within tolerance; E the chaos between the training points is lost (an
    interior failure). Returns the class, its description and the flags."""
    H = target_hopf
    hp = min(ev["hopf_C+"], key=lambda v: abs(v - H)) if ev["hopf_C+"] else None
    hm = min(ev["hopf_C-"], key=lambda v: abs(v - H)) if ev["hopf_C-"] else None
    maj = {round(g, 6): m for g, m in ev["labels"]}
    grid = sorted(maj, reverse=True)
    step = grid[0] - grid[1] if len(grid) > 1 else 0.0
    chaos_down = all(maj[g] == "chaotic" for g in grid if rA - 1e-9 <= g <= rB + 1e-9)
    end = ev.get("end_of_chaos")
    free = ev.get("chaos_free_below")
    below = None
    band = 0.0
    if free is not None:
        rest = [g for g in grid if g <= free + 1e-9]
        below = maj[rest[0]]
        n = 0
        while n < len(rest) and maj[rest[n]] == "fixed point":
            n += 1
        band = n * step
    end_ok = end is not None and free is not None and abs(end - target_end) <= chaos_end_tol + 1e-9
    flags = dict(
        chaos_down=chaos_down,
        end_of_chaos=end,
        chaos_free_below=free,
        below=below,
        band=band,
        hp=hp,
        hm=hm,
        upper_limit=ev.get("upper_limit"),
        computed_range=ev.get("computed_range"),
    )
    if not chaos_down:
        return "E", "chaos lost between the training points", flags
    if not end_ok:
        return "C1", f"chaos down to {end}, not within {chaos_end_tol:g} of {target_end:g}", flags
    if below == "fixed point":
        return "A", f"chaos -> fixed point (end of chaos {end:g})", flags
    return "C", f"chaos -> {below} (end of chaos {end:g})", flags
