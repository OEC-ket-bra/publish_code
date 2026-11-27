"""The Lorenz route, the events of a sweep, read off its rows (:func:`full_events`): where the origin is stable and how it loses stability
(:func:`origin_losses`, the pitchfork: a stable fixed point born on each side of the origin, in the model's state space), the Hopf points of C+ and C-, where the rank-1 label first becomes chaotic and first
leaves the target, and, from the origin's two unstable branches, where each starts to go over to the other side (the homoclinic
explosion) and where each stops coming to rest and is chaotic (the onset of the chaotic attractor).
"""

from __future__ import annotations

import numpy as np

from rcbif.analysis import unit_crossings


def origin_losses(rows, lead, radius, saturation):
    """Every grid interval, scanning upward, over which the origin loses stability (the modulus of its leading multiplier
    through 1), and how. ``x`` is the crossing interpolated linearly between the two grid points (the figures write the
    interval). At the upper grid point: ``multiplier`` (real positive, real negative or complex), ``continued`` (whether the
    origin there is the fixed point nearest, in the model's state space, to the origin of the lower grid point: the same fixed
    point followed across, not another one that took its place), and the fixed points ``near`` the origin -- unsaturated, other
    than the origin, nearer to it in state space than ``radius`` times the state scale (:func:`rcbif.lorenz_route.point.
    origin_geometry`) --, with name, stability, readout, side (along the origin's leading eigenvector) and distance.

    ``kind``: 'pitchfork' -- a real multiplier through +1, the origin continued, and a stable fixed point near it on each side;
    'real, one-sided' -- the same, but the stable fixed points near it lie on one side only; 'real, no stable fixed point near'
    -- no stable fixed point near it; 'real, origin not continued' -- the origin above is not the one below (a fold, say,
    where another fixed point takes the name); 'flip' / 'Hopf' for a real negative / complex multiplier. No mirror symmetry is
    asked of the pair."""
    out = []
    for r0, r1 in zip(rows[:-1], rows[1:]):
        f0, f1 = lead(r0, "origin"), lead(r1, "origin")
        if not (f0 and f1 and f0["mods"][0] < 1.0 <= f1["mods"][0]):
            continue
        re, im = f1["mu1"]
        m0, m1 = f0["mods"][0], f1["mods"][0]
        mult = "complex" if abs(im) > 1e-9 else ("real positive" if re > 0 else "real negative")
        state0 = np.asarray(f0["state"], float)
        nearest = min(r1["fixed_points"], key=lambda q: float(np.linalg.norm(np.asarray(q["state"], float) - state0)))
        continued = nearest is f1
        near = [
            q
            for q in r1["fixed_points"]
            if q is not f1
            and q["saturation"] <= saturation
            and q.get("origin_distance") is not None
            and q["origin_distance"] <= radius
        ]
        stable_sides = {q["side"] for q in near if q["stable"]}
        if mult == "complex":
            kind = "Hopf"
        elif mult == "real negative":
            kind = "flip"
        elif not continued:
            kind = "real, origin not continued"
        elif stable_sides == {-1, 1}:
            kind = "pitchfork"
        elif stable_sides:
            kind = "real, one-sided"
        else:  # a real multiplier through +1, the origin continued, no stable fixed point near it
            kind = "real, no stable fixed point near"
        out.append(
            {
                "between": [r0["x"], r1["x"]],
                "x": round(r0["x"] + (1.0 - m0) * (r1["x"] - r0["x"]) / (m1 - m0), 4),
                "multiplier": mult,
                "continued": continued,
                "kind": kind,
                "near": [
                    {
                        "class": q["class"],
                        "stable": q["stable"],
                        "side": q["side"],
                        "distance": round(q["origin_distance"], 5),
                        "readout": [round(v, 4) for v in q["readout"]],
                    }
                    for q in sorted(near, key=lambda q: q["origin_distance"])
                ],
            }
        )
    return out


def kind_from_orbits(fixed_point):
    """What the orbits that leave an unstable fixed point say about its Hopf crossing
    (:func:`rcbif.lorenz_route.point.leads_to`): 'supercritical' when they settle on a periodic orbit around it, 'undetermined'
    when one of them has not settled ('unresolved'), 'subcritical' otherwise -- they go to a chaotic attractor, to another fixed
    point, to a periodic orbit that visits both sides, or leave the target. No criticality is computed."""
    reached = (fixed_point["leads_to"] or "").split("|")
    if fixed_point["cycle_around"]:
        return "supercritical"
    elif "unresolved" in reached:
        return "undetermined"
    else:  # chaos, another fixed point, a cycle over both sides, or every orbit left
        return "subcritical"


def hopf_kind(members, k, away, step):
    """The kind of a Hopf crossing and the grid point it is read at. ``members`` are (x, fixed point) at the grid points where
    the fixed point is known, ``k`` the one next to the crossing on its unstable side, ``away`` (+1 or -1) the way from the
    crossing into that side. Next to the crossing the fixed point is so weakly unstable that an orbit hardly leaves it while
    it is followed; the kind is therefore read at the first grid point, from ``k`` on, at which the orbits have settled
    (:func:`kind_from_orbits` is not 'undetermined'), as long as the fixed point stays unstable and the grid points are
    neighbours. Returns ('undetermined', None) when there is no such grid point."""
    j = k
    while 0 <= j < len(members) and members[j][1]["pair_mod"] > 1.0:
        kind = kind_from_orbits(members[j][1])
        if kind != "undetermined":
            return kind, members[j][0]
        nxt = j + away
        if not 0 <= nxt < len(members) or abs(members[nxt][0] - members[j][0]) > 1.5 * step:
            break
        j = nxt
    return "undetermined", None


def runs_of(xs):
    """Consecutive grid points (the grid's own spacing) as [first, last] runs."""
    if not xs:
        return []
    step = min((b - a for a, b in zip(xs[:-1], xs[1:])), default=0.0)
    out = [[xs[0], xs[0]]]
    for a, b in zip(xs[:-1], xs[1:]):
        if b - a > 1.5 * step:
            out.append([b, b])
        else:
            out[-1][1] = b
    return out


def full_events(rows, pitchfork_radius, saturation):
    """The events along the sweep, read off the census and the labels: where the origin is stable and where it loses stability (its
    leading multiplier through 1; how, :func:`origin_losses` -- the pitchfork, its neighbourhood ``pitchfork_radius`` times the state
    scale), where the mirror pair C+- appears and where its complex pair crosses the unit circle (Hopf;
    :func:`rcbif.analysis.unit_crossings`; its kind, :func:`hopf_kind`), and where the rank-1 label first becomes chaotic and first
    leaves the target (diverged), scanning upward; between which grid points each of the origin's two unstable branches starts to go over to
    the other side (``homoclinic_+``, ``homoclinic_-``; ``homoclinic``: the intervals of either) and the first grid point at
    which each of them is chaotic instead of coming to rest (``branch_chaos_+``, ``branch_chaos_-``); the label and, for a
    fixed point, the name of the rank-1 attractor at every grid point."""
    ev = {}

    def lead(r, cls):
        f = [q for q in r["fixed_points"] if q["class"] == cls and q["saturation"] <= saturation]
        return f[0] if f else None

    o = [(r["x"], lead(r, "origin")) for r in rows]
    o = [(x, f["mods"][0]) for x, f in o if f]
    ev["origin_unstable"] = next((x1 for (x0, m0), (x1, m1) in zip(o[:-1], o[1:]) if m0 < 1.0 <= m1), None)
    ev["origin_stable"] = runs_of([x for x, m in o if m < 1.0])
    ev["origin_losses"] = origin_losses(rows, lead, pitchfork_radius, saturation)
    pf = next((d for d in ev["origin_losses"] if d["kind"] == "pitchfork"), None)
    ev["pitchfork"] = pf["x"] if pf else None
    ev["pitchfork_between"] = pf["between"] if pf else None
    ev["mirror_pair_from"] = next((r["x"] for r in rows if lead(r, "mirror pair")), None)

    def member(r, sign):  # C+ (readout x > 0) or C- (x < 0) of the mirror pair, tracked separately
        f = [
            q
            for q in r["fixed_points"]
            if q["class"] == "mirror pair"
            and q["saturation"] <= saturation
            and q["pair_mod"] is not None
            and sign * q["readout"][0] > 0
        ]
        # the nearest to the origin (not a far, spurious one)
        return min(f, key=lambda q: float(np.linalg.norm(q["readout"]))) if f else None

    step = min((b["x"] - a["x"] for a, b in zip(rows[:-1], rows[1:])), default=0.0)  # the grid's step
    for name, sign in (("C+", 1.0), ("C-", -1.0)):
        h = [(r["x"], member(r, sign)) for r in rows]
        h = [(x, f) for x, f in h if f]
        crossings, kinds, kind_xs = [], [], []
        for i, ((x0, f0), (x1, f1)) in enumerate(zip(h[:-1], h[1:])):  # one pair of grid points at a time
            at = unit_crossings([(x0, f0["pair_mod"]), (x1, f1["pair_mod"])], step)
            if not at:
                continue
            if f1["pair_mod"] > 1.0:  # unstable above the crossing
                k, away = i + 1, 1
            elif f0["pair_mod"] > 1.0:  # unstable below it
                k, away = i, -1
            else:
                raise ValueError(f"a crossing between {x0:g} and {x1:g} with no unstable side")
            kind, kind_x = hopf_kind(h, k, away, step)
            crossings.append(round(at[0], 4))
            kinds.append(kind)
            kind_xs.append(kind_x)
        ev[f"hopf_{name}"] = crossings
        ev[f"hopf_{name}_kind"] = kinds
        ev[f"hopf_{name}_kind_x"] = kind_xs  # the grid point each kind was read at (None: undetermined)
    ev["hopf"] = sorted(ev["hopf_C+"] + ev["hopf_C-"])
    ev["chaos_from"] = next((r["x"] for r in rows if r["label"] == "chaotic"), None)
    ev["leaves_from"] = next(
        (
            r["x"]
            for r in rows
            if r["label"] == "diverged" and r["x"] > (ev["chaos_from"] if ev["chaos_from"] is not None else -1e9)
        ),
        None,
    )
    # between which grid points a branch of the origin's unstable manifold starts to go over to the other side (no change of side
    # below, at least one above): read within each stretch of the separatrix method's domain, never across a grid point outside
    # it. Each branch is read on its own (a model that breaks x -> -x has them go over at different places); ``homoclinic``
    # holds the intervals of either
    for branch in "+-":
        flips, last = (
            [],
            None,
        )  # last: (x, whether the branch changed side) at the latest grid point of the current stretch
        for r in rows:
            b = {q["branch"]: q for q in r.get("separatrix", [])}.get(branch)
            if b is None or not b["applies"]:
                last = None
                continue
            if b["diverged"]:
                continue
            switched = b["switches"] > 0
            if last is not None and last[1] != switched:
                flips.append([last[0], r["x"]])
            last = (r["x"], switched)
        ev[f"homoclinic_{branch}"] = flips
    ev["homoclinic"] = [list(f) for f in sorted({tuple(f) for f in ev["homoclinic_+"] + ev["homoclinic_-"]})]
    # the first grid point at which a branch no longer comes to rest on C+- but is chaotic (the onset of the chaotic attractor,
    # read off the origin's unstable manifold): each branch on its own
    for branch in "+-":
        ev[f"branch_chaos_{branch}"] = next(
            (
                r["x"]
                for r in rows
                for q in r.get("separatrix", [])
                if q["branch"] == branch and q["applies"] and q["chaotic"]
            ),
            None,
        )
    ev["labels"] = [[r["x"], r["label"]] for r in rows]
    ev["fixed_point_class"] = [[r["x"], r["fixed_point_class"]] for r in rows if r["label"] == "fixed point"]
    return ev
