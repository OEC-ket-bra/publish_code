"""The Lorenz route, the events of a sweep, read off its rows (:func:`full_events`):

* where the origin is stable and how it loses stability (:func:`origin_events`, :func:`origin_losses`; the pitchfork: a stable
  fixed point born on each side of the origin, in the model's state space);
* where the mirror pair C+- appears and where C+ and C- each cross the unit circle (Hopf; :func:`hopf_events`);
* where the rank-1 label first becomes chaotic, and where it first leaves the target (diverged) -- above the first chaotic
  grid point when there is one, anywhere along the sweep when there is none (:func:`chaos_events`);
* from the origin's two unstable branches, where each starts to go over to the other side (the homoclinic explosion,
  :func:`homoclinic_events`) and where each stops coming to rest and is chaotic (the onset of the chaotic attractor,
  :func:`branch_chaos_events`);
* the label of every grid point (:func:`label_events`).
"""

from __future__ import annotations

import numpy as np

from rcbif.analysis import unit_crossings

# two values of the sweep variable closer than this are the same grid point (the grids are rounded to 6 decimals)
GRID_TOL = 1e-9
# two grid points less than this many grid steps apart are neighbours: no grid point lies between them
NEIGHBOUR_STEPS = 1.5


def first_unsaturated(row, name, saturation):
    """The first fixed point of a grid point's census named ``name`` whose share of units at the rails of tanh is at most
    ``saturation``, or None."""
    found = [q for q in row["fixed_points"] if q["class"] == name and q["saturation"] <= saturation]
    return found[0] if found else None


def pair_member(row, sign, saturation):
    """C+ (``sign`` +1: readout x > 0) or C- (``sign`` -1: x < 0) of the mirror pair at a grid point, each tracked on its own:
    of the unsaturated fixed points named 'mirror pair' that have a complex pair of multipliers and lie on that side, the one
    whose readout is nearest 0 (not a far, spurious one); None when there is none."""
    found = [
        q
        for q in row["fixed_points"]
        if q["class"] == "mirror pair"
        and q["saturation"] <= saturation
        and q["pair_mod"] is not None
        and sign * q["readout"][0] > 0
    ]
    return min(found, key=lambda q: float(np.linalg.norm(q["readout"]))) if found else None


def origin_losses(rows, radius, saturation):
    """Every grid interval, scanning upward, over which the origin loses stability (the modulus of its leading multiplier
    through 1), and how. ``x`` is the crossing interpolated linearly between the two grid points (the figures write the
    interval). At the upper grid point: ``multiplier`` (real positive, real negative or complex), ``continued`` (whether the
    origin there is the fixed point nearest, in the model's state space, to the origin of the lower grid point: the same fixed
    point followed across, not another one that took its place), and the fixed points ``near`` the origin -- unsaturated, other
    than the origin, nearer to it in state space than ``radius`` times the state scale
    (:func:`rcbif.lorenz_route.point.origin_geometry`) --, with name, stability, readout, side (along the origin's leading
    eigenvector) and distance.

    ``kind``: 'pitchfork' -- a real multiplier through +1, the origin continued, and a stable fixed point near it on each side;
    'real, one-sided' -- the same, but the stable fixed points near it lie on one side only; 'real, no stable fixed point near'
    -- no stable fixed point near it; 'real, origin not continued' -- the origin above is not the one below (a fold, say,
    where another fixed point takes the name); 'flip' / 'Hopf' for a real negative / complex multiplier. No mirror symmetry is
    asked of the pair."""
    out = []
    for r0, r1 in zip(rows[:-1], rows[1:]):
        f0, f1 = first_unsaturated(r0, "origin", saturation), first_unsaturated(r1, "origin", saturation)
        if not (f0 and f1 and f0["mods"][0] < 1.0 <= f1["mods"][0]):
            continue
        re, im = f1["mu1"]
        m0, m1 = f0["mods"][0], f1["mods"][0]
        # the leading multiplier has a modulus of at least 1 here, so a real one is not 0
        if abs(im) > 1e-9:
            mult = "complex"
        elif re > 0:
            mult = "real positive"
        elif re < 0:
            mult = "real negative"
        else:
            raise ValueError(f"a leading multiplier {re} + {im}i of modulus {m1} at x = {r1['x']:g}")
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
        elif mult == "real positive":
            if not continued:
                kind = "real, origin not continued"
            elif stable_sides == {-1, 1}:
                kind = "pitchfork"
            elif stable_sides:
                kind = "real, one-sided"
            else:  # no stable fixed point near the origin, on either side
                kind = "real, no stable fixed point near"
        else:
            raise ValueError(f"multiplier {mult!r}")
        out.append(
            {
                "between": [r0["x"], r1["x"]],
                # not rounded: rounded, a crossing near a grid point would land on it and lose its interval
                "x": r0["x"] + (1.0 - m0) * (r1["x"] - r0["x"]) / (m1 - m0),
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
    when one of them has not settled ('unresolved'), 'subcritical' otherwise -- they go to a chaotic attractor, a torus,
    another fixed point or a periodic orbit that visits both sides, or every one of them leaves the target. No criticality is
    computed."""
    reached = (fixed_point["leads_to"] or "").split("|")
    if fixed_point["cycle_around"]:
        return "supercritical"
    elif "unresolved" in reached:
        return "undetermined"
    else:  # 'chaotic', 'torus', 'fixed point', a 'period-k' orbit not around it, or no attractor reached ('')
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
        if not 0 <= nxt < len(members) or abs(members[nxt][0] - members[j][0]) > NEIGHBOUR_STEPS * step:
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
        if b - a > NEIGHBOUR_STEPS * step:
            out.append([b, b])
        else:
            out[-1][1] = b
    return out


def origin_events(rows, pitchfork_radius, saturation):
    """Where the origin is stable and where it loses stability: ``origin_unstable`` (the first grid point at which its leading
    multiplier has reached modulus 1, scanning upward), ``origin_stable`` (the runs of grid points where it is stable,
    :func:`runs_of`), ``origin_losses`` (every loss and how, :func:`origin_losses`; the pitchfork's neighbourhood is
    ``pitchfork_radius`` times the state scale), and the first pitchfork among them: ``pitchfork`` and ``pitchfork_between``."""
    moduli = [(r["x"], first_unsaturated(r, "origin", saturation)) for r in rows]
    moduli = [(x, f["mods"][0]) for x, f in moduli if f]
    losses = origin_losses(rows, pitchfork_radius, saturation)
    pitchfork = next((d for d in losses if d["kind"] == "pitchfork"), None)
    return {
        "origin_unstable": next((x1 for (x0, m0), (x1, m1) in zip(moduli[:-1], moduli[1:]) if m0 < 1.0 <= m1), None),
        "origin_stable": runs_of([x for x, m in moduli if m < 1.0]),
        "origin_losses": losses,
        "pitchfork": pitchfork["x"] if pitchfork else None,
        "pitchfork_between": pitchfork["between"] if pitchfork else None,
    }


def hopf_events(rows, saturation):
    """Where the mirror pair C+- first appears (``mirror_pair_from``), and, for C+ and for C- each on its own
    (:func:`pair_member`), where its complex pair of multipliers crosses the unit circle (``hopf_C+``, ``hopf_C-``: between
    neighbouring grid points, :func:`rcbif.analysis.unit_crossings`), the kind of each crossing (``hopf_C+_kind``, ...) and
    the grid point each kind is read at (``hopf_C+_kind_x``, ...; :func:`hopf_kind`); ``hopf``: the crossings of both, in
    order."""
    ev = {"mirror_pair_from": next((r["x"] for r in rows if first_unsaturated(r, "mirror pair", saturation)), None)}
    step = min((b["x"] - a["x"] for a, b in zip(rows[:-1], rows[1:])), default=0.0)  # the grid's step
    for name, sign in (("C+", 1.0), ("C-", -1.0)):
        members = [(r["x"], pair_member(r, sign, saturation)) for r in rows]
        members = [(x, f) for x, f in members if f]
        crossings, kinds, kind_xs = [], [], []
        for i, ((x0, f0), (x1, f1)) in enumerate(zip(members[:-1], members[1:])):  # one pair of grid points at a time
            at = unit_crossings([(x0, f0["pair_mod"]), (x1, f1["pair_mod"])], step)
            if not at:
                continue
            if f1["pair_mod"] > 1.0:  # unstable above the crossing
                k, away = i + 1, 1
            elif f0["pair_mod"] > 1.0:  # unstable below it
                k, away = i, -1
            else:
                raise ValueError(f"a crossing between {x0:g} and {x1:g} with no unstable side")
            kind, kind_x = hopf_kind(members, k, away, step)
            # not rounded (see origin_losses): it stays strictly between its two grid points
            crossings.append(float(at[0]))
            kinds.append(kind)
            kind_xs.append(kind_x)
        ev[f"hopf_{name}"] = crossings
        ev[f"hopf_{name}_kind"] = kinds
        ev[f"hopf_{name}_kind_x"] = kind_xs  # the grid point each kind was read at (None: undetermined)
    ev["hopf"] = sorted(ev["hopf_C+"] + ev["hopf_C-"])
    return ev


def chaos_events(rows):
    """Where the rank-1 label first becomes chaotic (``chaos_from``), and where it first leaves the target (``leaves_from``,
    the first grid point labelled diverged): strictly above ``chaos_from`` when the sweep has chaos, anywhere along it when it
    has none. Scanning upward; None when there is no such grid point."""
    chaos_from = next((r["x"] for r in rows if r["label"] == "chaotic"), None)
    if chaos_from is None:  # no chaos along the sweep: the first diverged grid point anywhere
        leaves_from = next((r["x"] for r in rows if r["label"] == "diverged"), None)
    else:  # chaos from chaos_from on: the first diverged grid point strictly above it
        leaves_from = next((r["x"] for r in rows if r["label"] == "diverged" and r["x"] > chaos_from), None)
    return {"chaos_from": chaos_from, "leaves_from": leaves_from}


def homoclinic_events(rows):
    """Between which grid points each of the origin's two unstable branches starts to go over to the other side
    (``homoclinic_+``, ``homoclinic_-``: no change of side below, at least one above; :mod:`rcbif.lorenz_route.separatrix`), and
    the intervals of either (``homoclinic``). Each branch is read on its own (a model that breaks x -> -x has them go over at
    different places), within each stretch of grid points where the separatrix method applies, never across a grid point
    outside it; a grid point where the branch has diverged says nothing and is passed over."""
    ev = {}
    for branch in "+-":
        flips = []
        # (x, whether the branch changed side) at the latest grid point read in the current stretch
        last = None
        for r in rows:
            reading = {q["branch"]: q for q in r.get("separatrix", [])}.get(branch)
            if reading is None or not reading["applies"]:  # outside the method's domain: the stretch ends
                last = None
                continue
            if reading["diverged"]:
                continue
            switched = reading["switches"] > 0
            if last is not None and last[1] != switched:
                flips.append([last[0], r["x"]])
            last = (r["x"], switched)
        ev[f"homoclinic_{branch}"] = flips
    ev["homoclinic"] = [list(f) for f in sorted({tuple(f) for f in ev["homoclinic_+"] + ev["homoclinic_-"]})]
    return ev


def branch_chaos_events(rows):
    """The first grid point at which each of the origin's two unstable branches no longer comes to rest on C+- but is chaotic
    (``branch_chaos_+``, ``branch_chaos_-``; the onset of the chaotic attractor, read off the origin's unstable manifold), each
    branch on its own; None when there is none."""
    return {
        f"branch_chaos_{branch}": next(
            (
                r["x"]
                for r in rows
                for q in r.get("separatrix", [])
                if q["branch"] == branch and q["applies"] and q["chaotic"]
            ),
            None,
        )
        for branch in "+-"
    }


def label_events(rows):
    """The rank-1 label at every grid point (``labels``) and, where it is a fixed point, that fixed point's name
    (``fixed_point_class``)."""
    return {
        "labels": [[r["x"], r["label"]] for r in rows],
        "fixed_point_class": [[r["x"], r["fixed_point_class"]] for r in rows if r["label"] == "fixed point"],
    }


def full_events(rows, pitchfork_radius, saturation):
    """The events along the sweep, read off the census and the labels of its rows (in increasing x), in this order: the origin
    (:func:`origin_events`), the mirror pair and its Hopf points (:func:`hopf_events`), chaos (:func:`chaos_events`), the
    homoclinic explosion (:func:`homoclinic_events`), the onset of the chaotic attractor on the origin's branches
    (:func:`branch_chaos_events`) and the labels (:func:`label_events`). A fixed point counts only when its share of units at
    the rails of tanh is at most ``saturation``."""
    return {
        **origin_events(rows, pitchfork_radius, saturation),
        **hopf_events(rows, saturation),
        **chaos_events(rows),
        **homoclinic_events(rows),
        **branch_chaos_events(rows),
        **label_events(rows),
    }
