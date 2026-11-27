"""The measurement of one point from many starts: its fixed points, the attractors its orbits reach, and their labels.

The same procedure is applied to whichever model is measured -- the closed loop of one readout at a feedback gain
(:class:`~rcbif.closed_loop.CloopEps`), the affine mixture of several closed-loop models (:class:`~rcbif.closed_loop.CloopMix`) or the
target's time-dt map (:class:`~rcbif.reference_map.ReferenceMap`); the gain, the mixture's weights and the target's parameters
are fixed when the model is built:

1. **fixed points** -- Newton (:func:`rcbif.analysis.fixed_point`) from the seeds the experiment hands in -- each
   experiment writes its own list --; the target's are its equilibria (:meth:`rcbif.reference_map.ReferenceMap.fixed_points`); each fixed
   point is named (by geometry, or by the equilibrium it stands for) and its multipliers recorded.
2. **orbits** -- one batched rollout from the training starts and from +- delta along every unstable direction of
   every unsaturated fixed point (a start next to a stable fixed point only falls back onto it), so coexisting
   attractors are found rather than assumed away. Orbits that left the target are counted as diverged and set aside: a
   sample outside the bounds of the point (:class:`TargetBounds` for a model of the target -- the box of the target's own
   records at the same parameter value, widened --; :class:`DataBounds` for the target itself -- ``runaway`` times the reach
   from the data's centre), or the reservoir pinned at the rails of tanh; only the remaining tails go on.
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
"""

from __future__ import annotations

import numpy as np

from rcbif import analysis
from rcbif.classify import (
    Thresholds,
    Windows,
    classify_orbit,
    complexity,
    dedupe_orbits,
    is_settled,
    orbit_stats,
    period_of_section,
    section,
)
from rcbif.reference_map import ReferenceMap
from rcbif.run_reservoir import state_saturation

DELTA = 1e-3  # fixed-point neighbourhood perturbation (state space)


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


def unstable_directions(model, state, limit: int = 3) -> list[np.ndarray]:
    """Unit directions along which the fixed point at ``state`` is unstable, largest multipliers first.

    A complex pair contributes the real and imaginary parts of its eigenvector (orthonormalised); at most ``limit``
    directions. The rollout starts are placed only along these.
    """
    vals, vecs = np.linalg.eig(analysis.jacobian(model, state))
    dirs: list[np.ndarray] = []
    for i in np.argsort(-np.abs(vals)):
        if abs(vals[i]) <= 1.0 or len(dirs) >= limit:
            break
        parts = [np.real(vecs[:, i])] + ([np.imag(vecs[:, i])] if abs(vals[i].imag) > 1e-12 else [])
        for d in parts:
            for u in dirs:
                d = d - (d @ u) * u
            n = float(np.linalg.norm(d))
            if n > 1e-8 and len(dirs) < limit:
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


def data_centre(model):
    """The centre of the data a model was trained on (the mean of its training samples; 0 for a model without any): what
    the divergence rule measures from."""
    series = getattr(model, "training_series", None)
    return np.mean(series, axis=0) if series is not None and np.size(series) else 0.0


class DataBounds:
    """Where the target itself is taken to have left: a sample that is not finite or lies farther than ``runaway`` times the reach
    from the data's centre (in its largest coordinate)."""

    def __init__(self, th: Thresholds, reach: float, centre):
        self.limit = th.runaway * reach
        self.centre = centre

    def outside(self, observations) -> np.ndarray:
        x = np.asarray(observations, float)
        return ~np.all(np.isfinite(x), axis=1) | (np.max(np.abs(x - self.centre), axis=1) > self.limit)


class TargetBounds:
    """Where a model of the target has left it: a sample that is not finite or lies outside the box of the target's own records
    at the same parameter value (``records``: their rows, in the readout's coordinates), widened on every side by ``margin`` times
    the box's size (its largest per-coordinate extent; no smaller than ``floor``: the box of a single point, a stable equilibrium
    the records do not reach, still has a neighbourhood). Where the target's records themselves leave (``records`` None, or not
    finite), the target has nothing bounded there and every sample is outside."""

    def __init__(self, records, margin: float, floor: float = 0.0):
        U = None if records is None else np.vstack([np.asarray(u, float).reshape(-1, np.shape(u)[-1]) for u in records])
        if U is None or not np.all(np.isfinite(U)):
            self.lo = self.hi = None
        else:
            lo, hi = U.min(axis=0), U.max(axis=0)
            widen = margin * max(float(np.max(hi - lo)), floor)
            self.lo, self.hi = lo - widen, hi + widen

    def outside(self, observations) -> np.ndarray:
        x = np.asarray(observations, float)
        if self.lo is None:  # the target has nothing bounded here
            return np.ones(x.shape[0], bool)
        return ~np.all(np.isfinite(x), axis=1) | np.any((x < self.lo) | (x > self.hi), axis=1)


def left_target(model, tail, final, th: Thresholds, bounds) -> str | None:
    """'diverged' when an orbit has left the target -- a sample of its tail is outside ``bounds`` (:class:`TargetBounds`,
    :class:`DataBounds`), or the reservoir is pinned at the rails of tanh (more than ``saturation`` of its units) -- or None."""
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
    read; it is a settled one wherever the group has one (an unresolved orbit comes after them)."""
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
    others.sort(
        key=lambda j: orbits[j]["status"] != "stationary"
    )  # stable sort: within each kind, in the order of the starts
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
    dropped; where its orbits land is counted instead. ``bounds``: where an orbit has left the target (:class:`TargetBounds`
    for a model of the target); None for the target itself (:class:`DataBounds`). ``eq_starts``: states standing for the target's stable equilibria at this point
    (the reservoir driven by each of them as a constant input): orbits from them find the model's fixed point that stands for
    such an equilibrium, where it is stable and within the bounds, even when no training start reaches it; an attractor reached
    only from them ranks below those the training starts reach.

    Returns ``point`` (the counts and the reading of the first two attractors in rank order), ``attractors`` (every
    attractor's record), ``fixed_points`` (the census), ``section`` (the section values of the rank-1 attractor's tail) and
    ``tails`` (the tails of the first ``keep_tails`` attractors, all of them when None).
    """
    reach = model.reach
    fps = _fixed_points(model, seeds)
    _name_fixed_points(fps, namer)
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
    all_starts = np.vstack(all_starts)
    if bounds is None:  # the target itself
        bounds = DataBounds(th, reach, data_centre(model))
    first_window = _window(model, all_starts, windows, th, bounds)
    gone = [left for _, _, left in first_window if left is not None]  # how each orbit that left the target left
    orbits = {j: {"tail": tail, "state": state} for j, (tail, state, left) in enumerate(first_window) if left is None}
    settle_orbits(model, orbits, windows, th, channel, reach, bounds)
    gone += [o["status"] for o in orbits.values() if o["status"] == "diverged"]
    for o in orbits.values():
        if o["fixed_point"] is not None:
            _add_to_census(fps, o["fixed_point"], namer)
    attractors = []
    nan = float("nan")
    for members in group_orbits(orbits, th, reach):
        first = orbits[members[0]]
        end_state = first["state"]
        if first["status"] == "fixed point":
            rec = first["stats"] | {"label": "fixed point", "_fixed_point": first["fixed_point"]["state"]}
            rec.update(lambda1=nan, lambda2=nan, lambda3=nan)
        elif first["status"] == "unresolved":
            rec = first["stats"] | {"label": "unresolved", "lambda1": nan, "lambda2": nan, "lambda3": nan}
        elif first["status"] == "stationary":  # a settled tail: read by its exponents
            le = analysis.lyapunov_spectrum(model, first["state"], count=3, steps=windows.le_steps)
            end_state = le.get("end_state")
            if end_state is None or not np.all(np.isfinite(end_state)):
                left = "diverged"
            else:
                left = left_target(model, np.atleast_2d(model.readout(end_state)), end_state, th, bounds)
            if left is not None:  # it left during its Lyapunov window: a transient, and so were the orbits with it
                gone += [left] * len(members)
                continue
            exponents = le["per_time"]
            if (
                np.isfinite(exponents[0]) and exponents[0] < -th.chaos_high
            ):  # contracting in every direction: still converging
                f, near = _newton_near(
                    model,
                    end_state,
                    np.atleast_2d(model.readout(end_state))[0],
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
        started_from = ",".join(sorted({kinds[j] for j in members}))
        same = [
            a
            for a in attractors
            if "_fixed_point" in rec
            and "_fixed_point" in a
            and np.linalg.norm(a["_fixed_point"] - rec["_fixed_point"]) < analysis.MERGE_TOL
        ]
        if same:  # the fixed point other orbits reached already
            same[0]["n_orbits"] += len(members)
            same[0]["started_from"] = _merge_started_from(same[0]["started_from"], started_from)
            same[0]["_members"] += members
            continue
        rec.update(
            n_extensions=first["n_extensions"],
            n_orbits=len(members),
            started_from=started_from,
            representative=members[0],
            end_state=end_state,
            _members=list(members),
            _tail=first["tail"],
        )
        attractors.append(rec)
    n_diverged = gone.count("diverged")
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
    for rec in attractors:
        if rec["label"] == "fixed point" and "_fixed_point" in rec:
            state = rec.pop("_fixed_point")
            rec["fixed_point_class"] = next(
                q["class"] for q in fps if np.linalg.norm(q["state"] - state) < analysis.MERGE_TOL
            )
        rec.pop("_members", None)
    attractors = [
        a for a in attractors if a["label"] != "transient chaos"
    ]  # a chaos its orbits leave is not an attractor
    attractors.sort(key=lambda a: (0 if "train" in a["started_from"] else 1, -complexity(a["label"])))
    point = {
        "n_starts": int(all_starts.shape[0]),
        "n_diverged": n_diverged,
        "n_attractors": len(attractors),
        "n_fixed_points": len(fps),
        "n_stable_fixed_points": sum(f["stable"] for f in fps),
        "fixed_point_classes": "|".join(f["class"] for f in fps),
    }
    for rank, a in enumerate(attractors[:2], start=1):
        for k in (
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
        ):
            point[f"rank{rank}_{k}"] = a.get(k)
    if not point["n_attractors"]:
        point["rank1_label"] = "diverged" if n_diverged else "unresolved"
    rep_tails = [a.pop("_tail") for a in attractors]
    return {
        "point": point,
        "attractors": attractors,
        "fixed_points": fps,
        "section": section(rep_tails[0], channel)[0].astype(np.float32) if attractors else np.zeros(0, np.float32),
        "tails": rep_tails if keep_tails is None else rep_tails[:keep_tails],
    }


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
    """The long-transient test of every chaotic attractor (in place). Up to ``n_orbits`` of the orbits that make it up (the representative
    from where its reading left it, the others from ``states``: where each was when it was read) run ``steps`` more steps. If any of them lands on a
    fixed point (a window whose amplitude is below ``point_fraction`` of the reach), settles on a periodic orbit (the last window settled
    with a period), or leaves the target, the chaos was a transient: its label becomes 'transient chaos' (the caller drops it), and the
    attractor it lands on is added to the list (or merged with the one already there). Returns how many orbits left."""
    block = windows.rollout_steps - windows.rollout_transient
    nan = float("nan")
    n_left = 0
    for rec in [a for a in attractors if a["label"] == "chaotic"]:
        mem = rec.get("_members", [rec["representative"]])
        S = np.vstack(
            [np.asarray(rec["end_state"], float)[None, :]]
            + [np.asarray(states[j], float)[None, :] for j in mem[1:n_orbits]]
        )
        res = model.rollout(S, steps)
        obs = np.asarray(res["observations"])
        ends = np.asarray(res["final_states"])
        landed = []
        for i in range(S.shape[0]):
            x = obs[:, i, :]
            bad = bounds.outside(x)
            if bad.any() or x.shape[0] < steps:
                landed.append((int(np.argmax(bad)) if bad.any() else x.shape[0], "diverged", None))
                continue
            hit = None
            for b0 in range(0, x.shape[0] - block + 1, block):
                if float(np.max(np.ptp(x[b0 : b0 + block], axis=0))) < th.point_fraction * reach:
                    hit = (b0, "fixed point", ends[i])
                    break
            if hit is None:
                seg = x[-block:]
                stats, pts = orbit_stats(seg, channel, th.coincide)
                if is_settled(stats, th) and period_of_section(pts, stats["amplitude"], th) > 0:
                    hit = (x.shape[0] - block, "periodic", ends[i])
            landed.append(hit)
        rec["transient_checked_tu"] = steps * float(model.dt)
        if not any(h is not None for h in landed):
            continue
        rec["label"] = "transient chaos"
        for i, h in enumerate(landed):
            if h is None:
                continue
            if h[1] == "diverged":
                n_left += 1
                continue
            x_end = obs[:, i, :]
            if h[1] == "fixed point":
                f, near = _newton_near(model, h[2], np.atleast_2d(model.readout(h[2]))[0], th.settling_fraction * reach)
                if f is None or not near:
                    continue
                _add_to_census(fps, f, namer)
                same = [
                    a
                    for a in attractors
                    if a["label"] == "fixed point"
                    and "_fixed_point" in a
                    and np.linalg.norm(a["_fixed_point"] - f["state"]) < analysis.MERGE_TOL
                ]
                if same:
                    same[0]["n_orbits"] += 1
                    same[0]["started_from"] = _merge_started_from(same[0]["started_from"], rec["started_from"])
                else:
                    stats, _ = orbit_stats(x_end[-block:], channel, th.coincide)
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
                            "representative": rec["representative"],
                            "end_state": h[2],
                            "_tail": x_end[-block:],
                            "_members": [],
                            "landed_from_transient": True,
                        }
                    )
            elif h[1] == "periodic":
                le = analysis.lyapunov_spectrum(model, h[2], count=3, steps=windows.le_steps)
                seg = x_end[-block:]
                new = classify_orbit(seg, le["per_time"], th, channel)
                same = [
                    a
                    for a in attractors
                    if a["label"] == new["label"]
                    and a is not rec
                    and abs(float(a.get("amplitude", 0)) - float(new["amplitude"]))
                    < 0.05 * max(float(new["amplitude"]), 1e-12)
                ]
                if same:
                    same[0]["n_orbits"] += 1
                else:
                    new.update(
                        lambda1=le["per_time"][0],
                        lambda2=le["per_time"][1],
                        lambda3=le["per_time"][2],
                        n_extensions=0,
                        n_orbits=1,
                        started_from=rec["started_from"],
                        representative=rec["representative"],
                        end_state=h[2],
                        _tail=seg,
                        _members=[],
                        landed_from_transient=True,
                    )
                    attractors.append(new)
    return n_left
