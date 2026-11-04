"""The measurement at one point of a sweep: fixed points, coexisting attractors and their classification.

The same procedure is applied to whichever model is being swept -- the closed loop of one readout at a feedback gain
(:class:`~rcbif.readout.ClosedLoop`), the affine mixture of several closed-loop models (:class:`~rcbif.mixing.Loop`) or the
target's time-dt map (:class:`~rcbif.reference_map.ReferenceMap`); the sweep variable handed in as ``eps`` is the gain for
the first and is ignored by the other two (the mixture's weights and the target's parameters are fixed when the model is built):

1. **fixed points** -- Newton from a set of seeds (the origin of state space, the linearised guess, a few training
   states, the fixed points of the previous grid point, the target's equilibria pulled back through the readout --
   for a mixture also the states reached by listening to each equilibrium's observation -- and points along the
   coordinate axes of the observation out to five times the reach, also pulled back); each is named (by geometry, or
   by the equilibrium it stands for) and its multipliers recorded.
2. **orbits** -- one batched rollout from the training starts and from +- delta along every unstable direction of
   every unsaturated fixed point (a start next to a stable fixed point only falls back onto it), so coexisting
   attractors are found rather than assumed away. Orbits that left the target are counted and set aside: blown up, or
   farther than ``runaway`` times the reach from the data's centre (diverged), then bounded but pinned at the rails of
   tanh (saturated, reservoir models only); only the remaining tails go on.
3. **attractors** -- the remaining tails are grouped by a Chamfer distance and one representative per group is brought
   to a readable state (:func:`settle`): a tail that is a point, or small or still shrinking with a stable fixed point
   found by Newton from its end state, is a fixed point (no exponents); a tail that has settled (the amplitude and the
   section spread of its two halves agree within ``settled_decay``) is read -- a Lyapunov run, then the classifier,
   unless its leading exponent is below ``-chaos_high``: contracting in every direction, such an orbit is still
   converging, and Newton from where the Lyapunov run left it decides between ``fixed point`` and ``unresolved``; a
   tail that has not settled, or a point sitting at an unstable fixed point, is followed for another rollout window
   and looked at again, up to ``max_extensions`` times; a tail that has still not settled after the last one (an orbit
   leaving a weakly unstable fixed point slowly, say) is recorded as ``unresolved`` and not classified. An orbit that leaves the
   target while it is followed, or during its Lyapunov window, was a transient and is counted as diverged or
   saturated. Groups that landed on the same attractor after being followed are merged. The groups are then ranked:
   those reached from the training starts first (the basin the data lives in), then by complexity (chaotic > torus >
   period-k > fixed point > unresolved > saturated). ``rank1`` is therefore the most complex attractor reached from
   the data; an attractor reached only from a fixed-point neighbourhood is a coexisting one and ranks below.
"""

from __future__ import annotations

import time

import numpy as np

from rcbif import analysis
from rcbif.classify import (Thresholds, classify_orbit, complexity, dedupe_orbits, fixed_point_class, is_settled,
                            orbit_stats, section, section_groups)
from rcbif.mixing import Loop
from rcbif.reference_map import ReferenceMap
from rcbif.windows import Windows

DELTA = 1e-3               # fixed-point neighbourhood perturbation (state space)
SEPARATRIX_CAPTURE = 0.25  # of the distance between the mirror pair: nearer than this, and staying, is capture
SEPARATRIX_EXIT = 1.0      # readout units: the clock of tau_exit starts when the branch is this far from the origin
FP_MERGE_TOL = 1e-6        # two Newton solutions closer than this (state space) are one fixed point
STORE_POINTS = 4000        # samples of the rank-1 orbit kept per grid point
AXIS_SEEDS = 10            # readout points along each coordinate axis, +-k * reach / 2 for k = 1 .. AXIS_SEEDS


# ---------------------------------------------------------------------------
# model adapters: the same calls for the closed loop, the mixture and the reference map
# ---------------------------------------------------------------------------

def _is_reference(model) -> bool:
    return isinstance(model, ReferenceMap)


def _is_mixture(model) -> bool:
    return isinstance(model, Loop)


def _matrix(model, eps):
    """The matrix handed to the analysis routines (a mixture has none: its apply / tangent ignore it)."""
    if _is_mixture(model):
        return model.Ws[0]
    return model.matrix(eps)


def _fixed_points(model, eps, seeds, w_cl):
    if _is_reference(model):
        return model.fixed_points(eps, seeds)
    if _is_mixture(model):
        return model.find_fixed_points(seeds, merge_tol=FP_MERGE_TOL)
    return analysis.find_fixed_points(model, eps, seeds, w_cl=w_cl, merge_tol=FP_MERGE_TOL)


def _jacobian(model, eps, state, w_cl):
    if _is_reference(model):
        return model.tangent(state, np.eye(3), eps)[1]
    if _is_mixture(model):
        return model.jacobian(state)
    return analysis.jacobian(model, eps, state, w_cl=w_cl)


def _lyapunov(model, eps, state, windows: Windows, w_cl):
    return analysis.lyapunov_spectrum(model, eps, state, count=3, steps=windows.le_steps, w_cl=w_cl)


def _saturation(model, state) -> float:
    return 0.0 if _is_reference(model) else analysis.state_saturation(state)


def _unstable_directions(model, eps, state, w_cl, limit: int = 3) -> list[np.ndarray]:
    """Unit directions along which the fixed point at ``state`` is unstable, largest multipliers first.

    A complex pair contributes the real and imaginary parts of its eigenvector (orthonormalised); at most ``limit``
    directions. The rollout starts are placed only along these.
    """
    vals, vecs = np.linalg.eig(_jacobian(model, eps, state, w_cl))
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


def separatrix_branches(model, eps: float, fps: list[dict], channel: int, w_cl, cfg: dict) -> list[dict]:
    """Sparrow's separatrix method on the origin's unstable manifold (Sparrow 1982, p. 32).

    The two orbits that leave the origin along its leading unstable direction, at ``+-delta``, are followed for
    ``horizon_time_units`` and read: the side of the first maximum of the section channel (the first excursion -- the
    gain where it flips is the homoclinic explosion), the number of times the side changes afterwards, and whether the
    orbit is finally captured by one of the mirror pair and when (the gain where capture stops is where the chaotic set
    becomes attracting). Nothing here feeds the classification: it is a separate rollout. Returns one row per branch,
    or none when the origin is absent or still stable.
    """
    lo, hi = cfg.get("eps", (-np.inf, np.inf))
    if not (float(lo) <= eps <= float(hi)):
        return []
    origin = next((f for f in fps if f["class"] == "origin"), None)
    if origin is None:
        return []
    dirs = _unstable_directions(model, eps, origin["state"], w_cl, limit=1)
    if not dirs:
        return []
    delta = float(cfg.get("delta", 1e-8))
    exit_radius = float(cfg.get("exit_radius", SEPARATRIX_EXIT))
    dt = float(model.dt)
    steps = int(round(float(cfg.get("horizon_time_units", 500.0)) / dt))
    block = max(1, int(round(float(cfg.get("block_time_units", 25.0)) / dt)))
    mirror = np.array([f["readout"] for f in fps if f["class"] == "mirror pair"], float)
    reach = float(model.reach)
    radius0 = SEPARATRIX_CAPTURE * (float(np.linalg.norm(mirror[0] - mirror[1])) if mirror.shape[0] >= 2 else 0.5 * reach)
    starts = np.stack([origin["state"] + delta * dirs[0], origin["state"] - delta * dirs[0]])
    chunks, state, done = [], starts, 0
    while done < steps:
        k = min(block, steps - done)
        res = model.rollout(eps, state, k)
        chunk = np.asarray(res["observations"]); chunks.append(chunk); state = np.asarray(res["final_states"]); done += k
        dead = ~np.all(np.isfinite(chunk[-1]), axis=1)
        near = np.zeros(chunk.shape[1], bool)
        if mirror.size:
            d = np.linalg.norm(chunk[:, :, None, :] - mirror[None, None, :, :], axis=3).min(axis=2)
            near = np.all(d <= radius0, axis=0)
        if np.all(near | dead):
            break
    obs = np.concatenate(chunks)
    radius = radius0
    here = np.asarray(origin["readout"], float)
    rows = []
    for j, branch in enumerate("+-"):
        orbit = obs[:, j, :]
        finite = np.all(np.isfinite(orbit), axis=1)
        n = int(np.argmin(finite)) if not finite.all() else orbit.shape[0]
        orbit = orbit[:n]
        side0 = float(np.sign(orbit[0, 0] - here[0])) if n else float("nan")
        row = {"eps": eps, "branch": branch, "delta": delta, "steps": n, "start_side": side0,
               "diverged": bool(n < obs.shape[0]), "horizon": float(obs.shape[0] * dt)}
        settled, tau, cut = False, float("nan"), n
        if n and mirror.shape[0]:
            far = np.flatnonzero(np.min(np.linalg.norm(orbit[:, None, :] - mirror[None, :, :], axis=2), axis=1) > radius)
            if far.size == 0 or far[-1] < n - 1:
                settled = True
                tau = float((far[-1] + 1) * model.dt) if far.size else 0.0
                cut = min(n, far[-1] + 2) if far.size else n
        sides = np.array([])
        if cut > 8:
            _, points = section(orbit[:cut], channel)
            sides = np.sign(points[:, 0] - here[0]) if points.size else np.array([])
        row["n_maxima"] = int(sides.size)
        row["first_side"] = float(sides[0]) if sides.size else float("nan")
        row["first_return"] = ("" if not sides.size or not np.isfinite(side0) else ("same" if sides[0] == side0 else "opposite"))
        row["lobe_switches"] = int(np.count_nonzero(np.diff(sides) != 0)) if sides.size > 1 else 0
        out = np.flatnonzero(np.linalg.norm(orbit - here, axis=1) > exit_radius) if n else np.array([], int)
        t_exit = float(out[0] * dt) if out.size else float("nan")
        row["settled"], row["tau"] = settled, tau
        row["t_exit"] = t_exit
        row["tau_exit"] = float(tau - t_exit) if (settled and np.isfinite(t_exit)) else float("nan")
        row["captured_side"] = "" if not settled else ("+" if orbit[-1, 0] > here[0] else "-")
        row["captured_same_side"] = ("" if not settled or not np.isfinite(side0) else ("same" if np.sign(orbit[-1, 0] - here[0]) == side0 else "opposite"))
        rows.append(row)
    return rows


def _name_fixed_points(fps: list[dict], reach: float, namer=None) -> None:
    """Attach the name and the stability flag to every fixed point of the census. ``namer(readout, others) -> str``
    names a point (default: by geometry, :func:`rcbif.classify.fixed_point_class`)."""
    readouts = [f["readout"] for f in fps]
    for f in fps:
        others = [r for r in readouts if r is not f["readout"]]
        f["class"] = namer(f["readout"], others) if namer else fixed_point_class(f["readout"], reach, others)
        f["stable"] = bool(f["max_modulus"] < 1.0)


def _left(model, tail, final, th: Thresholds, reach: float, centre) -> str | None:
    """How an orbit left the target -- ``diverged`` (not finite, or farther than ``runaway`` times the reach from the
    data's centre) or ``saturated`` (the reservoir at the rails) -- or None."""
    if not np.all(np.isfinite(tail)) or float(np.max(np.abs(tail - centre))) > th.runaway * reach:
        return "diverged"
    if _saturation(model, final) > th.saturation:
        return "saturated"
    return None


def _newton_near(model, eps, state, end_readout, tolerance, w_cl):
    """Newton from ``state``: the fixed point found (or None) and whether it lies within ``tolerance`` of the orbit's end."""
    found = _fixed_points(model, eps, [state], w_cl)
    f = found[0] if found else None
    near = f is not None and float(np.max(np.abs(f["readout"] - end_readout))) < tolerance
    return f, near


def _follow(model, eps, state, windows: Windows, th: Thresholds, reach: float, centre):
    """One more rollout window from ``state``: the new tail, the end state, and how the orbit left (or None)."""
    res = model.rollout(eps, np.asarray([state]), windows.rollout_steps)
    obs = np.asarray(res["observations"])[:, 0, :]
    final = np.asarray(res["final_states"])[0]
    tail = obs[windows.rollout_transient:]
    return tail, final, _left(model, tail, final, th, reach, centre)


def settle(model, eps, tail, state, windows: Windows, th: Thresholds, channel: int, reach: float, centre, w_cl):
    """Bring one grouped orbit to a state that can be read, following it for further windows if needed (see the module
    docstring). Returns ``(status, tail, state, stats, fixed_point, n_extensions)`` with ``status`` one of
    ``"fixed point"``, ``"stationary"`` (read it as it is), ``"unresolved"`` (a point still at an unstable fixed point
    after every extension), ``"diverged"`` / ``"saturated"`` (left the target while followed)."""
    n_ext = 0
    while True:
        stats, _ = orbit_stats(tail, channel, th.coincide)
        amp, decay = stats["amplitude"], stats["decay"]
        point = amp < th.point_fraction * reach
        f = None
        unstable_point = False
        if amp < th.settling_fraction * reach or decay < th.settled_decay:
            f, near = _newton_near(model, eps, state, tail[-1], max(amp, th.settling_fraction * reach), w_cl)
            if near and f["max_modulus"] < 1.0:
                return "fixed point", tail, state, stats, f, n_ext
            unstable_point = point and near
        if not unstable_point and is_settled(stats, th):
            return "stationary", tail, state, stats, None, n_ext
        if n_ext >= windows.max_extensions:              # still not settled after the whole budget: not read as an attractor
            return "unresolved", tail, state, stats, f if unstable_point else None, n_ext
        tail, state, left = _follow(model, eps, state, windows, th, reach, centre)
        if left is not None:
            return left, tail, state, stats, None, n_ext
        n_ext += 1


def fixed_point_seeds(model, eps, training_starts, previous, target_equilibria, w_cl) -> list[np.ndarray]:
    """Where Newton starts from (see the module docstring). ``target_equilibria``: the target's equilibria in observation
    coordinates (readout vectors)."""
    if _is_reference(model):
        return model.equilibrium_seeds(eps) + list(previous)
    n = model.size
    seeds = [np.zeros(n)]
    if not _is_mixture(model) or model.single:
        seeds.append(analysis.linear_fixed_point_guess(model.cl if _is_mixture(model) else model, eps, w_cl=w_cl))
    idx = np.linspace(0, training_starts.shape[0] - 1, min(4, training_starts.shape[0])).astype(int)
    seeds += [training_starts[i] for i in idx]
    seeds += list(previous)
    pinv = np.linalg.pinv(model.w_out)
    seeds += [np.clip(pinv @ np.asarray(v, float), -0.999, 0.999) for v in target_equilibria]
    if _is_mixture(model):                                  # the states reached by listening to each equilibrium's observation
        seeds += [model.listen_seed(float(np.atleast_1d(v)[0])) for v in target_equilibria] if model.w_out.shape[0] == 1 else []
    for axis in range(model.w_out.shape[0]):
        for k in range(1, AXIS_SEEDS + 1):
            for sign in (1.0, -1.0):
                v = np.zeros(model.w_out.shape[0])
                v[axis] = sign * k * model.reach / 2.0
                seeds.append(np.clip(pinv @ v, -0.999, 0.999))
    return seeds


# ---------------------------------------------------------------------------
# one grid point
# ---------------------------------------------------------------------------

def measure_point(model, eps: float, starts: np.ndarray, windows: Windows, th: Thresholds, channel: int,
                  previous_fixed_points=(), target_equilibria=(), keep_orbits: bool = False,
                  separatrix: dict | None = None, namer=None, keep_tails: int = 2) -> dict:
    """Fixed points, coexisting attractors and their classification at one grid point.

    ``namer`` names the fixed points (default by geometry); ``keep_tails`` representative tails (rank order) are
    returned under ``tails`` for the figures; ``separatrix``: the configuration of :func:`separatrix_branches` when the
    experiment asks for it, else None.
    """
    reach = model.reach
    w_cl = _matrix(model, eps)
    seeds = fixed_point_seeds(model, eps, starts, previous_fixed_points, target_equilibria, w_cl)
    fps = _fixed_points(model, eps, seeds, w_cl)
    _name_fixed_points(fps, reach, namer)
    sep = separatrix_branches(model, eps, fps, channel, w_cl, separatrix) if separatrix else []
    all_starts = [np.asarray(starts, float)]
    kinds = ["train"] * len(starts)
    for i, f in enumerate(fps):
        if f["saturation"] > th.saturation:
            continue
        for d in _unstable_directions(model, eps, f["state"], w_cl):
            all_starts.append(np.stack([f["state"] + DELTA * d, f["state"] - DELTA * d]))
            kinds += [f"fp{i}"] * 2
    all_starts = np.vstack(all_starts)
    res = model.rollout(eps, all_starts, windows.rollout_steps)
    obs = np.asarray(res["observations"])
    finals = np.asarray(res["final_states"])
    tails, members = [], []
    for j in range(obs.shape[1]):
        tail = obs[windows.rollout_transient:, j, :] if obs.shape[0] > windows.rollout_transient else obs[:0, j, :]
        if tail.shape[0] > 0 and np.all(np.isfinite(tail)):
            tails.append(tail)
            members.append(j)
    n_diverged = obs.shape[1] - len(tails)
    series = getattr(model, "training_series", None)
    centre = np.mean(series, axis=0) if series is not None and np.size(series) else np.zeros(obs.shape[2])
    kept_tails, kept_members = [], []
    n_saturated = 0
    for tail, j in zip(tails, members):
        left = _left(model, tail, finals[j], th, reach, centre)
        if left == "diverged":
            n_diverged += 1
        elif left == "saturated":
            n_saturated += 1
        else:
            kept_tails.append(tail)
            kept_members.append(j)
    tails, members = kept_tails, kept_members
    attractors = []
    nan = float("nan")
    if tails:
        groups = dedupe_orbits(tails, reach, point_fraction=th.point_fraction)
        for g in sorted(set(groups)):
            idx = [members[k] for k, gg in enumerate(groups) if gg == g]
            k_rep = groups.index(g)
            j = idx[0]
            status, tail, state, stats, f, n_ext = settle(model, eps, tails[k_rep], finals[j], windows, th, channel, reach, centre, w_cl)
            if f is not None and not any(np.linalg.norm(f["state"] - q["state"]) < FP_MERGE_TOL for q in fps):
                fps.append(f)
                _name_fixed_points(fps, reach, namer)
            if status == "stationary":
                le = _lyapunov(model, eps, state, windows, w_cl)
                end = le.get("end_state")
                if end is None or not np.all(np.isfinite(end)):
                    status = "diverged"
                else:
                    status = _left(model, np.atleast_2d(model.readout(end)), end, th, reach, centre) or status
            if status in ("diverged", "saturated"):
                if status == "saturated":
                    n_saturated += len(idx)
                else:
                    n_diverged += len(idx)
                continue
            tails[k_rep] = tail; end_state = state
            if status in ("fixed point", "unresolved"):
                rec = stats | {"label": status, "lambda1": nan, "lambda2": nan, "lambda3": nan}
                if status == "fixed point":
                    rec["_fixed_point"] = f["state"]
            else:
                lam = le["per_time"]; end_state = end
                if np.isfinite(lam[0]) and lam[0] < -th.chaos_high:
                    f2, near = _newton_near(model, eps, end, np.atleast_2d(model.readout(end))[0], max(stats["amplitude"], th.settling_fraction * reach), w_cl)
                    if near and f2["max_modulus"] < 1.0:
                        rec = stats | {"label": "fixed point", "_fixed_point": f2["state"]}
                        if not any(np.linalg.norm(f2["state"] - q["state"]) < FP_MERGE_TOL for q in fps):
                            fps.append(f2)
                            _name_fixed_points(fps, reach, namer)
                    else:
                        rec = stats | {"label": "unresolved"}
                else:
                    rec = classify_orbit(tail, lam, reach, th, channel)
                rec.update(lambda1=lam[0], lambda2=lam[1], lambda3=lam[2])
            rec.update(n_extensions=n_ext, n_orbits=len(idx), started_from=",".join(sorted({kinds[k] for k in idx})), representative=j, end_state=end_state)
            attractors.append(rec)
        if len(attractors) > 1 and any(a["n_extensions"] for a in attractors):
            regroup = dedupe_orbits([tails[members.index(a["representative"])] for a in attractors], reach, point_fraction=th.point_fraction)
            merged = []
            for g in sorted(set(regroup)):
                same = [a for a, gg in zip(attractors, regroup) if gg == g]
                keep = same[0]
                for other in same[1:]:
                    keep["n_orbits"] += other["n_orbits"]
                    keep["started_from"] = ",".join(sorted(set(keep["started_from"].split(",")) | set(other["started_from"].split(","))))
                merged.append(keep)
            attractors = merged
    for rec in attractors:
        if rec["label"] == "fixed point":
            state = rec.pop("_fixed_point")
            rec["fixed_point_class"] = next(q["class"] for q in fps if np.linalg.norm(q["state"] - state) < FP_MERGE_TOL)
    attractors.sort(key=lambda a: (0 if "train" in a["started_from"] else 1, -complexity(a["label"])))
    point = {"eps": eps, "n_starts": int(all_starts.shape[0]), "n_diverged": n_diverged, "n_saturated": n_saturated,
             "n_attractors": len(attractors), "n_fixed_points": len(fps), "n_stable_fixed_points": sum(f["stable"] for f in fps),
             "fixed_point_classes": "|".join(f["class"] for f in fps)}
    for rank, a in enumerate(attractors[:2], start=1):
        for k in ("label", "fixed_point_class", "period", "amplitude", "decay", "lambda1", "lambda2", "lambda3", "n_extensions", "n_section", "n_orbits", "started_from"):
            point[f"rank{rank}_{k}"] = a.get(k)
    if not attractors:
        point["rank1_label"] = "saturated" if n_saturated else "diverged" if n_diverged else "unresolved"
    stored = {}
    rep_tails = [tails[members.index(a["representative"])] for a in attractors]
    if attractors:
        rep = rep_tails[0]
        values, pts = section(rep, channel)
        stored["section"] = values.astype(np.float32)
        stored["section_points"] = pts.astype(np.float32)
        stored["section_group"] = section_groups(pts, int(attractors[0].get("period") or 0), th).astype(np.int16)
        keep = max(1, rep.shape[0] // STORE_POINTS)
        stored["orbit"] = rep[::keep].astype(np.float32)
        if len(attractors) > 1 and attractors[1]["label"] != "fixed point":
            rep2 = rep_tails[1]
            stored["orbit2"] = rep2[::max(1, rep2.shape[0] // STORE_POINTS)].astype(np.float32)
    if keep_orbits:
        stored["all_orbits"] = obs.astype(np.float32)
        stored["kinds"] = np.array(kinds)
    return {"point": point, "attractors": attractors, "fixed_points": fps, "stored": stored, "separatrix": sep, "tails": rep_tails[:keep_tails]}


# ---------------------------------------------------------------------------
# one column (a sweep of one model over a grid, continuing the fixed points)
# ---------------------------------------------------------------------------

def sweep_column(model, grid, starts, windows: Windows, th: Thresholds, channel: int, target_equilibria=(), keep_orbits_at=(),
                 tag: str = "", progress=None, store_at=None, separatrix: dict | None = None, namer=None) -> dict:
    """Sweep one model over ``grid`` (the sweep variable handed to the model as ``eps``), continuing the fixed points from
    one grid point to the next. ``store_at``: the grid values whose orbit and section are kept (None: every one)."""
    t0 = time.time()
    points, attractors, fixed_points, stored, separatrices = [], [], [], {}, []
    previous: list[np.ndarray] = []
    keep = {round(float(e), 9) for e in keep_orbits_at}
    store = None if store_at is None else {round(float(e), 9) for e in store_at}
    for k, eps in enumerate(grid):
        eps = float(eps)
        out = measure_point(model, eps, starts, windows, th, channel, previous_fixed_points=previous, target_equilibria=target_equilibria,
                            keep_orbits=round(eps, 9) in keep, separatrix=separatrix, namer=namer)
        previous = [f["state"] for f in out["fixed_points"]][:8]
        points.append(out["point"])
        for a in out["attractors"]:
            attractors.append({"eps": eps, **{kk: v for kk, v in a.items() if kk not in ("representative", "end_state")}})
        for f in out["fixed_points"]:
            mu = np.asarray(f["multipliers"]); lead = mu[np.argsort(-np.abs(mu))[:3]]
            row = {"eps": eps, "class": f["class"], "stable": f["stable"], "max_modulus": f["max_modulus"], "saturation": f["saturation"]}
            for d, v in enumerate(np.atleast_1d(f["readout"])):
                row[f"readout_{d}"] = float(v)
            for m in range(3):
                row[f"mu{m + 1}_re"] = lead[m].real if lead.size > m else np.nan; row[f"mu{m + 1}_im"] = lead[m].imag if lead.size > m else np.nan
            fixed_points.append(row)
        if store is None or round(eps, 9) in store:
            for name, arr in out["stored"].items():
                stored[f"{name}_{k:05d}"] = arr
        stored[f"eps_{k:05d}"] = np.float64(eps)
        if progress and (k + 1) % progress == 0:
            print(f"  {tag}{k + 1}/{len(grid)}  eps = {eps:.5f}  {out['point']['rank1_label']}  ({time.time() - t0:.0f} s)", flush=True)
        separatrices += out["separatrix"]
    return {"points": points, "attractors": attractors, "fixed_points": fixed_points, "stored": stored, "separatrix": separatrices}
