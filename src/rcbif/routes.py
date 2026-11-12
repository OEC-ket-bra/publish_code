"""The route of a mixture along decreasing rho(s), and its class against the target's route.

The target (Lorenz, going down): chaotic down to its end of chaos (24.06), the subcritical Hopf of C+- (24.74), stable C+- below
(then the homoclinic explosion at 13.93 and the pitchfork at 1 concern the fixed points' basins and existence, not the rank-1
label).
"""

from __future__ import annotations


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
    interior failure)."""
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
        return "E: chaos lost between the training points", flags
    if not end_ok:
        return f"C1: chaos down to {end}, not within {chaos_end_tol:g} of {target_end:g}", flags
    if below == "fixed point":
        return f"A: chaos -> fixed point (end of chaos {end:g})", flags
    return f"C: chaos -> {below} (end of chaos {end:g})", flags
