"""The measurement of one point from many starts: its fixed points, the attractors its orbits reach, and their labels.

The same procedure is applied to whichever model is measured -- the closed loop of one readout at a feedback gain
(:class:`~rcbif.closed_loop.CloopEps`), the affine mixture of several closed-loop models (:class:`~rcbif.closed_loop.CloopMix`) or the
target's time-dt map (:class:`~rcbif.reference_map.ReferenceMap`); the gain, the mixture's weights and the target's parameters
are fixed when the model is built:

1. **fixed points** -- Newton (:func:`rcbif.analysis.fixed_point`) from the seeds the experiment hands in -- each
   experiment writes its own list --; the target's are its equilibria (:meth:`rcbif.reference_map.ReferenceMap.fixed_points`); each fixed
   point is named (by geometry, or by the equilibrium it stands for) and its multipliers recorded.
2. **orbits** -- one batched rollout from the training starts, from the states the experiment hands in for the target's
   stable equilibria at the point (``eq_starts``), and from +- ``DELTA`` along every unstable direction of every unsaturated
   fixed point -- at most ``MAX_DIRECTIONS`` (3) directions per fixed point, those of the largest multipliers (a start next to a
   stable fixed point only falls back onto it) --, so coexisting attractors are found rather than assumed away. Orbits that
   left the target are counted as diverged and set aside: a sample outside the bounds of the point
   (:class:`rcbif.target_box.Box` for a model of the target -- the target's own extent over the parameter values its sweep
   explores, widened --; :class:`rcbif.target_box.DataBounds` for the target itself -- ``runaway`` times the reach from the
   data's centre), or the reservoir pinned at the rails of tanh; only the remaining tails go on.
3. **attractors** -- every remaining orbit is first brought to a readable state on its own (:func:`settle_orbits`): a tail
   that is a point, or small or still shrinking with a stable fixed point found by Newton from its end state, is at that
   fixed point; a tail that has settled (the amplitude and the section spread of its two halves agree within
   ``settled_decay``) is ready to be read; a tail that has not settled, or a point sitting at an unstable fixed point, is
   followed for another rollout window and looked at again, up to ``max_extensions`` times, and is ``unresolved`` if it
   has still not settled after the last one (an orbit leaving a weakly unstable fixed point slowly, say). An orbit that
   leaves the target while it is followed was a transient and is counted as diverged. Only then are the orbits
   grouped into attractors (:func:`group_orbits`): those at the same stable fixed point, and, among the others, those whose
   tails coincide (a Chamfer distance). Grouping the first window's tails and following one orbit per group would let one
   orbit of a transient decide for all that were with it at first. One orbit of each group of settled tails is read -- a
   Lyapunov run, then the classifier, unless its leading exponent is below ``-chaos_high``: contracting in every direction,
   such an orbit is still converging, and Newton from where the Lyapunov run left it decides between ``fixed point`` and
   ``unresolved``. A group whose orbit leaves the target during its Lyapunov window was a transient and is counted as
   diverged. The groups are then ranked: those reached from the training starts first (the basin the data lives in), then
   by complexity (chaotic > torus > period-k > fixed point > unresolved > diverged). ``rank1`` is
   therefore the most complex attractor reached from the data; an attractor reached only from a fixed-point neighbourhood
   is a coexisting one and ranks below.
4. **the long-transient test** (optional, ``transient_steps``) -- every chaotic attractor is followed for a long time from up to
   eight of its orbits (:func:`_check_transients`); a chaos that some of them leave -- for a fixed point, a periodic orbit or
   infinity -- is not an attractor: it is dropped, and the attractor its orbits land on is counted instead.

The point's ``extent`` is the smallest and largest value of each observed coordinate over the tails of all its attractors
(:func:`rcbif.target_box.extent`): the target's, over the points of its run, make the box its models are held to.
"""

from __future__ import annotations

import numpy as np

from rcbif import analysis
from rcbif.classify import (
    Thresholds,
    Windows,
    chamfer_distance,
    classify_orbit,
    complexity,
    dedupe_orbits,
    is_settled,
    orbit_stats,
    period_of_section,
    section,
    widest_swing,
)
from rcbif.closed_loop import state_saturation
from rcbif.reference_map import ReferenceMap
from rcbif.target_box import DataBounds, data_centre, extent

# how far from a fixed point, along each of its unstable directions (unit vectors), the two starts placed there lie: in the
# model's own state space -- the reservoir's for a closed loop, the target's (x, y, z) for the target
DELTA = 1e-3
# the unstable directions of a fixed point the starts are placed along, at most (those of the largest multipliers)
MAX_DIRECTIONS = 3
# a multiplier whose imaginary part is above this is one of a complex pair: the imaginary part of its eigenvector is a direction too
COMPLEX_PART = 1e-12
# a direction whose part across the directions already taken has a norm below this lies in their span: it is not taken
INDEPENDENT_NORM = 1e-8
# the columns of a point's first two attractors in its row (rank1_<key>, rank2_<key>), in this order
RANK_KEYS = (
    "label",
    "fixed_point_class",
    "period",
    "amplitude",
    "decay",
    "lambda1",
    "lambda2",
    "lambda3",
    "n_extensions",
    "n_section",
    "n_orbits",
    "started_from",
)


# ---------------------------------------------------------------------------
# model adapters: the calls that differ between the closed loops and the reference map
# ---------------------------------------------------------------------------


def _is_reference(model) -> bool:
    return isinstance(model, ReferenceMap)


def _fixed_points(model, seeds):
    """The distinct fixed points reached by Newton from ``seeds`` on a closed loop; the target's are its equilibria (no seeds)."""
    if _is_reference(model):
        return model.fixed_points(merge_tol=analysis.MERGE_TOL)
    return analysis.find_fixed_points(model, seeds, merge_tol=analysis.MERGE_TOL)


def _readout(model, state) -> np.ndarray:
    """What the model reads out at one state, as a 1-D array."""
    return np.atleast_2d(model.readout(state))[0]


def even_rows(X, k):
    """``k`` rows of ``X`` evenly spread from the first to the last: the starts of a point (and some of Newton's seeds)."""
    return X[np.linspace(0, X.shape[0] - 1, k).astype(int)]


def unstable_directions(model, state, limit: int = MAX_DIRECTIONS) -> list[np.ndarray]:
    """Unit directions along which the fixed point at ``state`` is unstable, largest multipliers first.

    A complex pair contributes the real and imaginary parts of its eigenvector (orthonormalised); at most ``limit``
    directions. The rollout starts are placed only along these.
    """
    vals, vecs = np.linalg.eig(analysis.jacobian(model, state))
    dirs: list[np.ndarray] = []
    for i in np.argsort(-np.abs(vals)):
        if abs(vals[i]) <= 1.0 or len(dirs) >= limit:
            break
        parts = [np.real(vecs[:, i])] + ([np.imag(vecs[:, i])] if abs(vals[i].imag) > COMPLEX_PART else [])
        for d in parts:
            for u in dirs:
                d = d - (d @ u) * u
            n = float(np.linalg.norm(d))
            if n > INDEPENDENT_NORM and len(dirs) < limit:
                dirs.append(d / n)
    return dirs


def _name_fixed_points(fps: list[dict], namer) -> None:
    """Attach the name and the stability flag to every fixed point of the census. ``namer(readout, others) -> str`` is the
    experiment's (by the equilibrium a point stands for, or by geometry)."""
    readouts = [f["readout"] for f in fps]
    for f in fps:
        others = [r for r in readouts if r is not f["readout"]]
        f["class"] = namer(f["readout"], others)
        f["stable"] = bool(f["max_modulus"] < 1.0)


def _add_to_census(fps: list[dict], found: dict, namer) -> None:
    """Add a fixed point found on the way (from an orbit's end) to the census unless it is there, and name the census again
    (a name can depend on the other fixed points)."""
    if not any(np.linalg.norm(found["state"] - f["state"]) < analysis.MERGE_TOL for f in fps):
        fps.append(found)
        _name_fixed_points(fps, namer)


def _attractor_at(attractors: list[dict], state) -> dict | None:
    """The attractor of ``attractors`` that is the fixed point at ``state`` (within ``MERGE_TOL`` of it), or None."""
    return next(
        (
            a
            for a in attractors
            if "_fixed_point" in a and np.linalg.norm(a["_fixed_point"] - state) < analysis.MERGE_TOL
        ),
        None,
    )


def left_target(model, tail, final, th: Thresholds, bounds) -> str | None:
    """'diverged' when an orbit has left the target -- a sample of its tail is outside ``bounds`` (:class:`rcbif.target_box.Box`,
    :class:`rcbif.target_box.DataBounds`), or the reservoir is pinned at the rails of tanh (more than ``saturation`` of its
    units) -- or None."""
    if bounds.outside(tail).any():
        return "diverged"
    if not _is_reference(model) and state_saturation(final) > th.saturation:
        return "diverged"
    return None


def _newton_near(model, state, end_readout, tolerance):
    """The fixed point the orbit's end ``state`` is at (or None) -- by Newton from it on a closed loop, the nearest equilibrium
    for the target -- and whether it lies within ``tolerance`` of the orbit's end."""
    found = _fixed_points(model, [state])
    if _is_reference(model) and found:
        found = [min(found, key=lambda f: float(np.linalg.norm(f["state"] - state)))]
    f = found[0] if found else None
    near = f is not None and float(np.max(np.abs(f["readout"] - end_readout))) < tolerance
    return f, near


def _window(model, states, windows: Windows, th: Thresholds, bounds) -> list[tuple]:
    """One rollout window from a stack of states: for each orbit its tail (the window after its transient), its end state,
    and 'diverged' when it left the target (:func:`left_target`), else None."""
    res = model.rollout(np.asarray(states), windows.rollout_steps)
    obs = np.asarray(res["observations"])
    ends = np.asarray(res["final_states"])
    out = []
    for i in range(obs.shape[1]):
        tail = obs[windows.rollout_transient :, i, :]
        left = left_target(model, tail, ends[i], th, bounds) if tail.shape[0] else "diverged"
        out.append((tail, ends[i], left))
    return out


def _read(model, tail, state, th: Thresholds, channel: int, reach: float):
    """What an orbit's tail is, if it can be read yet. Returns ``(status, stats, fixed_point)``: ``"fixed point"`` (a point, or
    small or still shrinking, with a stable fixed point found by Newton from its end state: the third entry), ``"stationary"``
    (the amplitude and the section spread of its two halves agree: ready for its exponents), or None -- not yet: a tail still
    changing, or a point sitting at an unstable fixed point (then the third entry)."""
    stats, _ = orbit_stats(tail, channel, th.coincide)
    amplitude = stats["amplitude"]
    at_unstable = None
    if amplitude < th.settling_fraction * reach or stats["decay"] < th.settled_decay:
        f, near = _newton_near(model, state, tail[-1], max(amplitude, th.settling_fraction * reach))
        if near and f["max_modulus"] < 1.0:
            return "fixed point", stats, f
        if near and amplitude < th.point_fraction * reach:
            at_unstable = f
    if at_unstable is None and is_settled(stats, th):
        return "stationary", stats, None
    return None, stats, at_unstable


def settle_orbits(model, orbits: dict, windows: Windows, th: Thresholds, channel: int, reach: float, bounds):
    """Bring every orbit to a state that can be read, each on its own, in place (see the module docstring).

    ``orbits``: ``{number: {"tail", "state"}}`` after the first window. Each one gets ``status`` -- ``"fixed point"``,
    ``"stationary"`` (read it as it is), ``"unresolved"`` (still not readable after ``max_extensions`` further windows),
    ``"diverged"`` (left the target while followed) --, ``stats``, ``fixed_point`` (the stable one it reached,
    the unstable one it still sits at, or None) and ``n_extensions``. The orbits that cannot be read yet are followed together,
    one batched rollout per window.
    """
    waiting = list(orbits)
    for n_ext in range(windows.max_extensions + 1):
        unread = []
        for j in waiting:
            o = orbits[j]
            o["status"], o["stats"], o["fixed_point"] = _read(model, o["tail"], o["state"], th, channel, reach)
            o["n_extensions"] = n_ext
            if o["status"] is None:
                unread.append(j)
        if not unread:
            return
        if n_ext == windows.max_extensions:  # still not settled after the whole budget: not read as an attractor
            for j in unread:
                orbits[j]["status"] = "unresolved"
            return
        followed = _window(model, np.stack([orbits[j]["state"] for j in unread]), windows, th, bounds)
        waiting = []
        for j, (tail, state, left) in zip(unread, followed):
            if left is None:
                orbits[j].update(tail=tail, state=state)
                waiting.append(j)
            else:
                orbits[j].update(status=left, fixed_point=None)


def group_orbits(orbits: dict, th: Thresholds, reach: float) -> list[list[int]]:
    """The settled orbits that are on the same attractor, as lists of orbit numbers: those at the same stable fixed point, and,
    among the others, those whose tails coincide (:func:`rcbif.classify.dedupe_orbits`). A group's first orbit is the one that is
    read; it is a settled one wherever the group has one (an unresolved orbit comes after them). An orbit that left the target
    is in no group."""
    at_fixed_point: list[tuple[np.ndarray, list[int]]] = []
    others = []
    for j, o in orbits.items():
        if o["status"] == "fixed point":
            state = o["fixed_point"]["state"]
            for known, members in at_fixed_point:
                if np.linalg.norm(state - known) < analysis.MERGE_TOL:
                    members.append(j)
                    break
            else:
                at_fixed_point.append((state, [j]))
        elif o["status"] in ("stationary", "unresolved"):
            others.append(j)
        elif o["status"] == "diverged":  # counted by the caller, on no attractor
            continue
        else:
            raise ValueError(f"orbit {j}: unknown status {o['status']!r}")
    # a stable sort: the settled tails first, and within each status in the order of the starts
    others.sort(key=lambda j: orbits[j]["status"] != "stationary")
    index = dedupe_orbits([orbits[j]["tail"] for j in others], reach, th)
    by_tail = [[j for j, g in zip(others, index) if g == k] for k in sorted(set(index))]
    return [members for _, members in at_fixed_point] + by_tail


def _merge_started_from(a: str, b: str) -> str:
    """The union of two ``started_from`` lists (comma-separated kinds of starts)."""
    return ",".join(sorted(set(a.split(",")) | set(b.split(","))))


# ---------------------------------------------------------------------------
# one grid point
# ---------------------------------------------------------------------------


def measure_point(
    model,
    starts: np.ndarray,
    windows: Windows,
    th: Thresholds,
    channel: int,
    seeds,
    namer,
    keep_tails: int | None = 2,
    transient_steps: int = 0,
    transient_orbits: int = 8,
    bounds=None,
    eq_starts=None,
) -> dict:
    """Fixed points, coexisting attractors and their classification at one grid point.

    ``seeds``: where the search for fixed points starts from (states of the model), the experiment's list. ``namer`` names the
    fixed points (the experiment's). ``transient_steps`` > 0 runs the long-transient test of every chaotic attractor
    (:func:`_check_transients`): a chaos that some of its orbits leave within that many steps is not an attractor and is
    dropped; where its orbits land is counted instead. ``bounds``: where an orbit has left the target
    (:class:`rcbif.target_box.Box` for a model of the target); None for the target itself (:class:`rcbif.target_box.DataBounds`).
    ``eq_starts``: states standing for the target's stable equilibria at this point (the reservoir driven by each of them as a
    constant input): orbits from them find the model's fixed point that stands for such an equilibrium, where it is stable and
    within the bounds, even when no training start reaches it; an attractor reached only from them ranks below those the
    training starts reach.

    Returns ``point`` (the counts and the reading of the first two attractors in rank order), ``attractors`` (every
    attractor's record), ``fixed_points`` (the census), ``section`` (the section values of the rank-1 attractor's tail),
    ``tails`` (the tails of the first ``keep_tails`` attractors, all of them when None) and ``extent`` (the smallest and largest
    value of each observed coordinate over the tails of all the attractors, :func:`rcbif.target_box.extent`; None without one).
    """
    reach = model.reach
    fps = _fixed_points(model, seeds)
    _name_fixed_points(fps, namer)
    all_starts, kinds = _starts(model, starts, eq_starts, fps, th)
    if bounds is None:  # the target itself
        bounds = DataBounds(th, reach, data_centre(model))
    orbits, n_diverged = _first_window(model, all_starts, windows, th, bounds)
    settle_orbits(model, orbits, windows, th, channel, reach, bounds)
    n_diverged += sum(o["status"] == "diverged" for o in orbits.values())
    for o in orbits.values():
        if o["fixed_point"] is not None:
            _add_to_census(fps, o["fixed_point"], namer)
    attractors = []
    for members in group_orbits(orbits, th, reach):
        first = orbits[members[0]]
        reading = _read_group(model, first, windows, th, channel, reach, bounds, fps, namer)
        # None: it left the target during its Lyapunov window -- a transient, and so were the orbits with it
        if reading is None:
            n_diverged += len(members)
            continue
        rec, end_state = reading
        _add_attractor(attractors, rec, end_state, first, members, kinds)
    if transient_steps > 0:  # is each chaotic attractor an attractor, or a long transient?
        n_diverged += _check_transients(
            model,
            attractors,
            {j: o["state"] for j, o in orbits.items()},
            fps,
            windows,
            th,
            channel,
            reach,
            bounds,
            namer,
            int(transient_steps),
            int(transient_orbits),
        )
    attractors = _ranked(attractors, fps)
    point = _point_summary(attractors, fps, int(all_starts.shape[0]), n_diverged)
    rep_tails = [a.pop("_tail") for a in attractors]
    return {
        "point": point,
        "attractors": attractors,
        "fixed_points": fps,
        "section": section(rep_tails[0], channel)[0].astype(np.float32) if attractors else np.zeros(0, np.float32),
        "tails": rep_tails if keep_tails is None else rep_tails[:keep_tails],
        "extent": extent(rep_tails),
    }


def _starts(model, starts, eq_starts, fps: list[dict], th: Thresholds) -> tuple[np.ndarray, list[str]]:
    """Every start of the rollout, stacked, and the kind of each (what an attractor's ``started_from`` lists): the training
    starts ('train'), the states standing for the target's stable equilibria ('eq'), and the two starts at +- ``DELTA`` along each
    unstable direction (:func:`unstable_directions`) of the fixed point number i of the census ('fp<i>'), unless it is
    saturated."""
    all_starts = [np.asarray(starts, float)]
    kinds = ["train"] * len(starts)
    if eq_starts is not None and len(eq_starts):
        all_starts.append(np.asarray(eq_starts, float))
        kinds += ["eq"] * len(eq_starts)
    for i, f in enumerate(fps):
        if f["saturation"] > th.saturation:
            continue
        for d in unstable_directions(model, f["state"]):
            all_starts.append(np.stack([f["state"] + DELTA * d, f["state"] - DELTA * d]))
            kinds += [f"fp{i}"] * 2
    return np.vstack(all_starts), kinds


def _first_window(model, all_starts: np.ndarray, windows: Windows, th: Thresholds, bounds) -> tuple[dict, int]:
    """The first rollout window from every start: the orbits still with the target, ``{number of the start: {"tail",
    "state"}}``, and how many left it."""
    first_window = _window(model, all_starts, windows, th, bounds)
    orbits = {j: {"tail": tail, "state": state} for j, (tail, state, left) in enumerate(first_window) if left is None}
    return orbits, sum(left is not None for _, _, left in first_window)


def _read_group(model, first: dict, windows: Windows, th: Thresholds, channel: int, reach: float, bounds, fps, namer):
    """The attractor a group of orbits is on, read off its first orbit ``first`` (as :func:`settle_orbits` left it): its record
    and the state the reading ended at (where the orbit was, or where its Lyapunov window left it); None when the orbit left
    the target during that window. A fixed point the reading finds on the way joins the census ``fps``."""
    nan = float("nan")
    if first["status"] == "fixed point":
        rec = first["stats"] | {"label": "fixed point", "_fixed_point": first["fixed_point"]["state"]}
        rec.update(lambda1=nan, lambda2=nan, lambda3=nan)
        return rec, first["state"]
    elif first["status"] == "unresolved":
        return first["stats"] | {"label": "unresolved", "lambda1": nan, "lambda2": nan, "lambda3": nan}, first["state"]
    elif first["status"] == "stationary":  # a settled tail: read by its exponents
        return _read_by_exponents(model, first, windows, th, channel, reach, bounds, fps, namer)
    else:
        raise ValueError(f"an orbit of status {first['status']!r} is in no group")


def _read_by_exponents(
    model, first: dict, windows: Windows, th: Thresholds, channel: int, reach: float, bounds, fps, namer
):
    """A settled tail read by its Lyapunov exponents (:func:`_read_group`): the classifier's label, unless the leading exponent
    says the orbit is still converging -- then Newton from where the Lyapunov window left it decides between a stable fixed point
    and ``unresolved``."""
    le = analysis.lyapunov_spectrum(model, first["state"], count=3, steps=windows.le_steps)
    end_state = le.get("end_state")
    if end_state is None or not np.all(np.isfinite(end_state)):
        return None
    if left_target(model, _readout(model, end_state)[None, :], end_state, th, bounds) is not None:
        return None
    exponents = le["per_time"]
    # contracting in every direction: still converging
    if np.isfinite(exponents[0]) and exponents[0] < -th.chaos_high:
        f, near = _newton_near(
            model,
            end_state,
            _readout(model, end_state),
            max(first["stats"]["amplitude"], th.settling_fraction * reach),
        )
        if near and f["max_modulus"] < 1.0:
            rec = first["stats"] | {"label": "fixed point", "_fixed_point": f["state"]}
            _add_to_census(fps, f, namer)
        else:
            rec = first["stats"] | {"label": "unresolved"}
    else:
        rec = classify_orbit(first["tail"], exponents, th, channel)
    rec.update(lambda1=exponents[0], lambda2=exponents[1], lambda3=exponents[2])
    return rec, end_state


def _add_attractor(
    attractors: list[dict], rec: dict, end_state, first: dict, members: list[int], kinds: list[str]
) -> None:
    """Add the attractor of a group of orbits (``members``, the numbers of their starts; ``kinds``, the kind of every start):
    ``rec`` as read off its first orbit ``first``, ending at ``end_state``. A fixed point other orbits reached already is not
    added again: the group is counted with it."""
    started_from = ",".join(sorted({kinds[j] for j in members}))
    same = None
    if "_fixed_point" in rec:  # a fixed point: is it one other orbits reached already?
        same = _attractor_at(attractors, rec["_fixed_point"])
    if same is not None:
        same["n_orbits"] += len(members)
        same["started_from"] = _merge_started_from(same["started_from"], started_from)
        same["_members"] += members
        return
    rec.update(
        n_extensions=first["n_extensions"],
        n_orbits=len(members),
        started_from=started_from,
        end_state=end_state,
        _members=list(members),
        _tail=first["tail"],
    )
    attractors.append(rec)


def _ranked(attractors: list[dict], fps: list[dict]) -> list[dict]:
    """The attractors as the point reports them: a fixed point named by its census entry (``fixed_point_class``), the transient
    chaos left out (a chaos its orbits leave is not an attractor), in rank order -- those the training starts reach first, then
    by complexity (a stable sort: otherwise in the order they were found)."""
    for rec in attractors:
        if rec["label"] == "fixed point" and "_fixed_point" in rec:
            state = rec.pop("_fixed_point")
            rec["fixed_point_class"] = next(
                q["class"] for q in fps if np.linalg.norm(q["state"] - state) < analysis.MERGE_TOL
            )
        del rec["_members"]
    attractors = [a for a in attractors if a["label"] != "transient chaos"]
    attractors.sort(key=lambda a: (0 if "train" in a["started_from"] else 1, -complexity(a["label"])))
    return attractors


def _point_summary(attractors: list[dict], fps: list[dict], n_starts: int, n_diverged: int) -> dict:
    """The point's counts and the reading of its first two attractors in rank order (``rank1_<key>``, ``rank2_<key>`` for the
    keys of ``RANK_KEYS``); without an attractor, ``rank1_label`` says whether every orbit left the target ('diverged') or not
    ('unresolved')."""
    point = {
        "n_starts": n_starts,
        "n_diverged": n_diverged,
        "n_attractors": len(attractors),
        "n_fixed_points": len(fps),
        "n_stable_fixed_points": sum(f["stable"] for f in fps),
        "fixed_point_classes": "|".join(f["class"] for f in fps),
    }
    for rank, a in enumerate(attractors[:2], start=1):
        for k in RANK_KEYS:
            point[f"rank{rank}_{k}"] = a.get(k)
    if not point["n_attractors"]:
        point["rank1_label"] = "diverged" if n_diverged else "unresolved"
    return point


# ---------------------------------------------------------------------------
# the long-transient test
# ---------------------------------------------------------------------------


def _check_transients(
    model,
    attractors,
    states,
    fps,
    windows: Windows,
    th: Thresholds,
    channel,
    reach,
    bounds,
    namer,
    steps,
    n_orbits,
):
    """The long-transient test of every chaotic attractor (in place). Up to ``n_orbits`` of the orbits that make it up
    (:func:`_transient_starts`) run ``steps`` more steps. If any of them lands on a fixed point, settles on a periodic orbit or
    leaves the target (:func:`_landing`), the chaos was a transient: its label becomes 'transient chaos' (the caller drops it),
    and the attractor each orbit lands on is added to the list, or counted with the one already there, which then takes the
    kinds of starts the chaos was reached from (:func:`_land_on_fixed_point`, :func:`_land_on_periodic_orbit`). Returns how many
    orbits left the target (an orbit that leaves while its periodic orbit is read by its exponents included)."""
    block = windows.rollout_steps - windows.rollout_transient
    n_left = 0
    for rec in [a for a in attractors if a["label"] == "chaotic"]:
        S = _transient_starts(rec, states, n_orbits)
        res = model.rollout(S, steps)
        obs = np.asarray(res["observations"])
        ends = np.asarray(res["final_states"])
        landed = [_landing(obs[:, i, :], ends[i], steps, block, th, channel, reach, bounds) for i in range(S.shape[0])]
        if all(h is None for h in landed):  # every one of its orbits is still chaotic: an attractor
            continue
        rec["label"] = "transient chaos"
        for i, h in enumerate(landed):
            if h is None:  # this orbit is still chaotic
                continue
            kind, end = h
            if kind == "diverged":
                n_left += 1
            elif kind == "fixed point":
                _land_on_fixed_point(model, attractors, rec, obs[:, i, :][-block:], end, fps, th, channel, reach, namer)
            elif kind == "periodic":
                seg = obs[:, i, :][-block:]
                if _land_on_periodic_orbit(model, attractors, rec, seg, end, windows, th, channel, reach, bounds):
                    n_left += 1
            else:
                raise ValueError(f"unknown landing {kind!r}")
    return n_left


def _transient_starts(rec: dict, states: dict, n_orbits: int) -> np.ndarray:
    """Where the long-transient test follows the chaotic attractor ``rec`` from: the orbit that was read, from where its
    Lyapunov window left it (``end_state``), and the next of its orbits, up to ``n_orbits`` in all, from where each was when it
    was read (``states``, by orbit number)."""
    return np.vstack(
        [np.asarray(rec["end_state"], float)[None, :]]
        + [np.asarray(states[j], float)[None, :] for j in rec["_members"][1:n_orbits]]
    )


def _landing(x: np.ndarray, end, steps: int, block: int, th: Thresholds, channel: int, reach: float, bounds):
    """Where one orbit of the long-transient test went (``x``: its observations over the test; ``end``: its final state):
    ``("diverged", None)`` -- it left the target (a sample outside ``bounds``), or its rollout stopped before ``steps``;
    ``("fixed point", end)`` -- a window of ``block`` steps (the windows taken one after another from the start) has a widest
    coordinate swing below ``point_fraction`` of the reach; ``("periodic", end)`` -- its last window has settled with a period;
    None -- none of these: it is still chaotic."""
    if bounds.outside(x).any() or x.shape[0] < steps:
        return "diverged", None
    for b0 in range(0, x.shape[0] - block + 1, block):
        if widest_swing(x[b0 : b0 + block]) < th.point_fraction * reach:
            return "fixed point", end
    stats, pts = orbit_stats(x[-block:], channel, th.coincide)
    if is_settled(stats, th) and period_of_section(pts, stats["amplitude"], th) > 0:
        return "periodic", end
    return None


def _land_on_fixed_point(model, attractors, rec, seg, end, fps, th: Thresholds, channel, reach, namer) -> None:
    """An orbit of the transient chaos ``rec`` that came to rest (``seg``: its last window; ``end``: its final state). The fixed
    point Newton finds from ``end``, if it lies within ``settling_fraction`` of the reach of the orbit's end, joins the census
    and is counted with the attractor that is that fixed point already, or added as a new one."""
    f, near = _newton_near(model, end, _readout(model, end), th.settling_fraction * reach)
    if f is None or not near:
        return
    _add_to_census(fps, f, namer)
    same = _attractor_at(attractors, f["state"])
    if same is not None:
        same["n_orbits"] += 1
        same["started_from"] = _merge_started_from(same["started_from"], rec["started_from"])
    else:
        stats, _ = orbit_stats(seg, channel, th.coincide)
        nan = float("nan")
        attractors.append(
            stats
            | {
                "label": "fixed point",
                "_fixed_point": f["state"],
                "lambda1": nan,
                "lambda2": nan,
                "lambda3": nan,
                "n_extensions": 0,
                "n_orbits": 1,
                "started_from": rec["started_from"],
                "end_state": end,
                "_tail": seg,
                "_members": [],
            }
        )


def _land_on_periodic_orbit(
    model, attractors, rec, seg, end, windows: Windows, th: Thresholds, channel, reach: float, bounds
) -> bool:
    """An orbit of the transient chaos ``rec`` that settled on a periodic orbit (``seg``: its last window; ``end``: its final
    state), read by its exponents from ``end`` and the classifier, as a settled tail is (:func:`_read_by_exponents`). If it
    leaves the target during that Lyapunov window, it has left: returns True. Otherwise it is counted with another attractor of
    the same label whose orbit it lies on (:func:`_same_orbit`, the test :func:`rcbif.classify.dedupe_orbits` groups orbits by),
    which takes the kinds of starts the chaos was reached from (the attractors are ranked by them), or added as a new one;
    returns False."""
    le = analysis.lyapunov_spectrum(model, end, count=3, steps=windows.le_steps)
    le_end = le.get("end_state")
    if le_end is None or not np.all(np.isfinite(le_end)):
        return True
    if left_target(model, _readout(model, le_end)[None, :], le_end, th, bounds) is not None:
        return True
    new = classify_orbit(seg, le["per_time"], th, channel)
    same = [
        a for a in attractors if a["label"] == new["label"] and a is not rec and _same_orbit(seg, a["_tail"], reach, th)
    ]
    if same:
        same[0]["n_orbits"] += 1
        same[0]["started_from"] = _merge_started_from(same[0]["started_from"], rec["started_from"])
    else:
        new.update(
            lambda1=le["per_time"][0],
            lambda2=le["per_time"][1],
            lambda3=le["per_time"][2],
            n_extensions=0,
            n_orbits=1,
            started_from=rec["started_from"],
            end_state=end,
            _tail=seg,
            _members=[],
        )
        attractors.append(new)
    return False


def _same_orbit(a: np.ndarray, b: np.ndarray, reach: float, th: Thresholds) -> bool:
    """Whether two settled tails that are not points lie on the same orbit: their chamfer distance is below ``same_orbit`` of
    the larger of their widest swings (or of the size of a point, ``point_fraction`` of the reach), as in
    :func:`rcbif.classify.dedupe_orbits`. Mirror images of each other (the same swings, another place) are two orbits."""
    tiny = th.point_fraction * reach
    return chamfer_distance(a, b) < th.same_orbit * max(widest_swing(a), widest_swing(b), tiny)
