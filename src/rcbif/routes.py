"""The route of a mixture along decreasing rho(s), and its class against the target's route.

The target (Lorenz, going down): chaotic down to 24.06, the subcritical Hopf of C+- at 24.74, stable C+- below (then the
homoclinic explosion at 13.93 and the pitchfork at 1 concern the fixed points' basins and existence, not the majority label).
"""

from __future__ import annotations

import numpy as np

from rcbif import lorenz_x as L


def segments(majority):
    """Run-length encoding of the majority label along DECREASING rho(s): [label, from (high), to (low)]."""
    segs = []
    for rho, m in sorted(majority, key=lambda v: -v[0]):
        if segs and segs[-1][0] == m:
            segs[-1][2] = rho
        else:
            segs.append([m, rho, rho])
    return segs


def route_string(segs):
    return " -> ".join(f"{m} {hi:g}" + (f"-{lo:g}" if lo != hi else "") for m, hi, lo in segs)


def route_class(ev, rA, rB, hopf_tol=1.0, chaos_end_tol=1.5, band_min=1.0):
    """The DOWNWARD route from rho_B against the target's; what happens above rho_B (the upward extrapolation) is reported
    separately as the upper limit. Flags: chaos_down = the majority is chaotic at every grid point of [rho_A, rho_B] (no interior
    failure); hopf_ok = both Hopf points within ``hopf_tol`` of 24.74; end = the end of chaos going down (the lowest grid point with
    any chaotic start; the target's 24.06, allowed within ``chaos_end_tol``); below = the majority label at the first chaos-free
    grid point; band = how far (in rho) the fixed-point majority runs down from there without a break; shape_ok = the return map
    at 28 passes. Classes: A chaos -> Hopf -> stable C+- band >= ``band_min`` (the target's route); B the band is shorter; C the
    Hopf is right but the chaos hands over to something else (periodic orbit, divergence); C1 the chaos continues more than
    ``chaos_end_tol`` below the target's end; D no Hopf within tolerance; E the chaos between the samples is lost (an interior
    failure). '(shape at 28 fails)' is appended when the chaos between the samples is not the right one."""
    H = L.RHO_HOPF; hp = min(ev["hopf_C+"], key=lambda v: abs(v - H)) if ev["hopf_C+"] else None; hm = min(ev["hopf_C-"], key=lambda v: abs(v - H)) if ev["hopf_C-"] else None
    hopf_ok = hp is not None and hm is not None and abs(hp - H) < hopf_tol and abs(hm - H) < hopf_tol
    maj = {round(g, 6): m for g, m in ev["majority"]}; grid = sorted(maj, reverse=True); step = grid[0] - grid[1] if len(grid) > 1 else 0.0
    chaos_down = all(maj[g] == "chaotic" for g in grid if rA - 1e-9 <= g <= rB + 1e-9)
    t28 = ev.get("tent28"); shape_ok = bool(t28 and np.isfinite(t28[0]) and t28[0] < 0.05 and t28[1] > 0.8)
    end = ev.get("end_of_chaos"); free = ev.get("chaos_free_below"); below = None; band = 0.0
    if free is not None:
        rest = [g for g in grid if g <= free + 1e-9]; below = maj[rest[0]]; n = 0
        while n < len(rest) and maj[rest[n]] == "fixed point":
            n += 1
        band = n * step
    end_ok = end is not None and free is not None and abs(end - L.RHO_ATTR) <= chaos_end_tol + 1e-9
    flags = dict(hopf_ok=hopf_ok, chaos_down=chaos_down, shape_ok=shape_ok, end_of_chaos=end, chaos_free_below=free, below=below, band=band, hp=hp, hm=hm,
                 upper_limit=ev.get("upper_limit"), computed_range=ev.get("computed_range"))
    tail = "" if shape_ok else " (shape at 28 fails)"
    if not chaos_down:
        return "E: chaos lost between the samples" + tail, flags
    if not hopf_ok:
        return f"D: no Hopf within {hopf_tol:g} of {H:.2f} (C+ {hp}, C- {hm})" + tail, flags
    if not end_ok:
        return f"C1: chaos continues below the Hopf down to {end}" + tail, flags
    if below == "fixed point" and band >= band_min - 1e-9:
        return f"A: chaos -> Hopf -> stable C+- (end of chaos {end:g}, band {band:g})" + tail, flags
    if below == "fixed point":
        return f"B: chaos -> Hopf -> stable C+- band only {band:g}" + tail, flags
    return f"C: chaos -> Hopf -> {below} (not a fixed point)" + tail, flags
