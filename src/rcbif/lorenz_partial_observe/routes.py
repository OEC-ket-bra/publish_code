"""Fig. 3, the class of a route: the rank-1 labels of a sweep along decreasing rho against the target's route -- chaotic down
to its end of chaos (r_A = 24.06), a fixed point (C+-) below -- and how far up the chaos is carried above the training points.

The events of the sweep itself (pitchfork, homoclinic explosion, Hopf, the onset of chaos) are those of
:mod:`rcbif.lorenz_route.events`, as in Fig. 1; what is read here is what Fig. 3 adds, one letter per sweep so that no run is
hand-picked.
"""

from __future__ import annotations

from rcbif.lorenz_route.events import GRID_TOL


def chaotic_anywhere(row):
    """Whether a chaotic attractor exists at a grid point: rank 1 or coexisting."""
    return "chaotic" in row["labels"].split("|")


def sweep_chaos_end(rows, rho_a):
    """The sweep's end of chaos going down from rho_A: the lowest grid point at which a chaotic attractor still exists (rank 1
    or coexisting; the run of such grid points that contains rho_A), and the first grid point below it without one (None when
    the grid ends first)."""
    end, below = None, None
    for r in sorted((r for r in rows if r["x"] <= rho_a + GRID_TOL), key=lambda r: -r["x"]):
        if not chaotic_anywhere(r):
            below = r["x"]
            break
        end = r["x"]
    return end, below


def upper_limit(rows, rho_b):
    """Going up from rho_B: the first grid point whose rank-1 label is not chaotic (None when the grid ends first)."""
    return next((r["x"] for r in rows if r["x"] > rho_b + GRID_TOL and r["label"] != "chaotic"), None)


def segments(rows):
    """Run-length encoding of the rank-1 label along DECREASING rho: [label, from (high), to (low)]."""
    segs = []
    for r in sorted(rows, key=lambda r: -r["x"]):
        if segs and segs[-1][0] == r["label"]:
            segs[-1][2] = r["x"]
        else:
            segs.append([r["label"], r["x"], r["x"]])
    return segs


def route_string(segs):
    """The segments as one line of text: 'chaotic 37.5-24.5 -> fixed point 24.25-21.75 -> ...'."""
    return " -> ".join(f"{m} {hi:g}" + (f"-{lo:g}" if lo != hi else "") for m, hi, lo in segs)


def route_class(rows, rho_a, rho_b, target_end, chaos_end_tol):
    """The DOWNWARD route from rho_B against the target's (chaotic down to ``target_end``, a fixed point -- C+- -- below); what
    happens above rho_B (the upward extrapolation) is reported separately as the upper limit. Flags: chaos_down = the rank-1
    label is chaotic at every grid point of [rho_A, rho_B] (no interior failure); end_of_chaos = the sweep's end of chaos going
    down (:func:`sweep_chaos_end`; the target's is ``target_end``, allowed within ``chaos_end_tol``); below = the rank-1 label
    at the first grid point below it, and below_fixed_point = the name of that attractor when it is a fixed point; band = how
    far (in rho) the fixed-point label runs down from that grid point without a break. Classes: A the chaos between the
    training points, ending within tolerance of the target's end, and a fixed point of the mirror pair (the target's C+-)
    right below it (the target's route); C the chaos ends within tolerance but hands over to something else (a fixed point
    that is not C+-, a periodic orbit, a torus, an unresolved orbit or divergence); C1 the chaos does not end within
    tolerance; E the chaos between the training points is lost (an interior failure). Returns the class, its description and
    the flags."""
    down = sorted(rows, key=lambda r: -r["x"])
    step = down[0]["x"] - down[1]["x"] if len(down) > 1 else 0.0
    chaos_down = all(r["label"] == "chaotic" for r in down if rho_a - GRID_TOL <= r["x"] <= rho_b + GRID_TOL)
    end, free = sweep_chaos_end(rows, rho_a)
    below, below_fixed_point, band = None, None, 0.0
    if free is not None:
        rest = [r for r in down if r["x"] <= free + GRID_TOL]
        below = rest[0]["label"]
        below_fixed_point = rest[0]["fixed_point_class"]
        n = 0
        while n < len(rest) and rest[n]["label"] == "fixed point":
            n += 1
        band = n * step
    end_ok = end is not None and free is not None and abs(end - target_end) <= chaos_end_tol + GRID_TOL
    flags = dict(
        chaos_down=chaos_down,
        end_of_chaos=end,
        chaos_free_below=free,
        below=below,
        below_fixed_point=below_fixed_point,
        band=band,
        upper_limit=upper_limit(rows, rho_b),
    )
    if not chaos_down:
        return "E", "chaos lost between the training points", flags
    elif not end_ok:
        return "C1", f"chaos down to {end}, not within {chaos_end_tol:g} of {target_end:g}", flags
    elif below == "fixed point" and below_fixed_point == "mirror pair":
        return "A", f"chaos -> fixed point (end of chaos {end:g})", flags
    elif below == "fixed point":
        return "C", f"chaos -> fixed point that is not C+-: {below_fixed_point} (end of chaos {end:g})", flags
    # the other rank-1 labels of a grid point that has no chaotic attractor, as the one below the end of chaos has not
    elif below in ("torus", "unresolved", "diverged") or below.startswith("period-"):
        return "C", f"chaos -> {below} (end of chaos {end:g})", flags
    else:
        raise ValueError(f"the rank-1 label {below!r} below the end of chaos at {end:g}")
