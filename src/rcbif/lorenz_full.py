"""The Lorenz system fully observed (Fig. 1): its conventions (:class:`Setup`, read from the configs), its two methods, and the
events read off a sweep.

* the target: the Lorenz system of data.json, rho the parameter, and its time-dt map (:mod:`rcbif.systems`);
* the records: one orbit of the target from each start of rc.json, warm-up + rows samples each, nothing discarded;
* the readout: one least-squares fit over the rows of all records, each driven from the zero state (rc.json: ridge, rcond);
* method 1, the line: the models of two samples rho_A, rho_B mixed as (1 - s) Phi_A + s Phi_B (:class:`rcbif.closed_loop.CloopMix`), read at
  rho(s) = rho_A + s (rho_B - rho_A);
* method 2, the gain: the model of one sample with its feedback scaled, s -> tanh((A + eps W_in W_out) s + b)
  (:class:`rcbif.closed_loop.CloopEps`);
* every point is read by :func:`rcbif.multistart.measure_point` with the settings of classifier.json, the target by the same procedure on
  its time-dt map (:class:`rcbif.reference_map.ReferenceMap`) from states of its records;
* the fixed points are named by :func:`namer` (the geometric names, with one origin), for the model and the target alike;
* Sparrow's separatrix method (:func:`separatrix_branches`): the two branches of the origin's unstable manifold followed at every
  point, a rollout apart from the classification;
* the events of a sweep (:func:`full_events`): where the origin is stable and how it loses stability (:func:`origin_losses`, the
  pitchfork), the Hopf points of C+ and C-, where the rank-1 label first becomes chaotic and first leaves the target, and the flips
  of the side each of the origin's two unstable branches is captured on (the homoclinic explosion).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rcbif import analysis, multistart
from rcbif.classify import Thresholds, Windows, fixed_point_class, section
from rcbif.closed_loop import CloopMix
from rcbif.reference_map import ReferenceMap
from rcbif.run_reservoir import drive, even_rows, fit, listen_seed, reach_of
from rcbif.systems import Lorenz, integrate


@dataclass(frozen=True)
class Setup:
    """The conventions of a Fig. 1 run, read from its configs: the target and its sampling (data.json), the records the models are
    trained on and the readout (rc.json), and the measurement of a point and the events (classifier.json)."""

    sigma: float
    beta: float
    dt: float
    substeps: int
    starts: tuple
    warm: int
    rows: int
    ridge: float
    rcond: float | None
    windows: Windows
    th: Thresholds
    channel: int  # the coordinate whose maxima make the section
    n_starts: int  # the rollout starts of a point: evenly spaced rows of the training states (of the target's records)
    transient_steps: int  # the long-transient test of every chaotic attractor, in map steps (0: off)
    separatrix: dict | None
    # the pair born where the origin loses stability is judged where it reaches ``pair_judged`` of the reach, and is a mirror
    # pair when one member's mirror image lies within ``mirror_tol`` of its size of the other
    pair_judged: float
    mirror_tol: float

    @staticmethod
    def from_config(cfg: dict) -> "Setup":
        data, rc, cl = cfg["data"], cfg["rc"], cfg["classifier"]
        return Setup(
            sigma=float(data["sigma"]),
            beta=float(data["beta"]),
            dt=float(data["dt"]),
            substeps=int(data["substeps"]),
            starts=tuple(tuple(float(v) for v in s) for s in rc["records"]["starts"]),
            warm=int(rc["records"]["warm"]),
            rows=int(rc["records"]["rows"]),
            ridge=float(rc["readout"]["ridge"]),
            rcond=rc["readout"]["rcond"],
            windows=Windows.from_config(cl["windows"]),
            th=Thresholds.from_config(cl),
            channel="xyz".index(cl["section"]),
            n_starts=int(cl["n_starts"]),
            transient_steps=int(round(float(cl["transient_check_tu"]) / float(data["dt"]))),
            separatrix=cl.get("separatrix"),
            pair_judged=float(cl["events"]["pair_judged"]),
            mirror_tol=float(cl["events"]["mirror_tol"]),
        )

    def system(self, rho):
        return Lorenz(sigma=self.sigma, rho=float(rho), beta=self.beta)


def records(setup: Setup, rho):
    """One orbit per start, warm-up + rows samples, nothing discarded."""
    return [
        integrate(setup.system(rho), np.asarray(s, float), setup.warm + setup.rows, setup.dt, substeps=setup.substeps)
        for s in setup.starts
    ]


def train(setup: Setup, res, rho):
    """The readout at rho: every record driven from the zero state, the first ``warm`` rows washing it out, one least-squares fit over
    the (state, next sample) pairs of all records. Returns W_out, the fit's NRMSE, the training states, the samples they predict and
    what the least-squares solve kept (:func:`rcbif.run_reservoir.fit`)."""
    train_rows = slice(setup.warm, setup.warm + setup.rows)
    pairs = [(drive(res, u)[train_rows], u[train_rows]) for u in records(setup, rho)]
    return fit(pairs, setup.ridge, setup.rcond)


def namer(reach, th: Thresholds):
    """The names of the fixed points in Fig. 1: those of :func:`rcbif.classify.fixed_point_class` (the origin, on the z axis, a mirror
    pair, other), except that only the fixed point nearest the origin (and any within ``th.same_origin`` x reach of it: the same
    point found twice) is the origin. The pair born at the pitchfork stays within the geometric tolerance of the origin (``th.origin_fraction`` x
    reach) for a while after it and is named by the rest of the rules -- a mirror pair, or 'other' when the model breaks the symmetry."""

    def name(readout, others):
        r = np.asarray(readout, float)
        pts = [r] + [np.asarray(o, float) for o in others]
        nearest = min(pts, key=lambda q: float(np.max(np.abs(q))))
        if (
            float(np.max(np.abs(r))) < th.origin_fraction * reach
            and float(np.max(np.abs(r - nearest))) < th.same_origin * reach
        ):
            return "origin"
        return fixed_point_class(r, reach, others, 0.0, th.mirror_fraction)

    return name


# ------------------------------------------------------------------------------------------------------ the separatrix
def separatrix_branches(model, fps: list[dict], attractors: list[dict], channel: int, cfg: dict) -> list[dict]:
    """Sparrow's separatrix method on the origin's unstable manifold (Sparrow 1982, p. 32).

    The two orbits that leave the origin along its leading unstable direction, at ``+-delta`` (branch '+' is the one that
    leaves towards larger x, '-' the other), are followed for ``horizon_time_units`` and read: the side of the first maximum
    of the section channel, the number of times the side changes afterwards, and whether the orbit is finally captured by one
    of the mirror pair and on which side (where that side flips along a sweep is the homoclinic explosion).

    The method applies only where the model's own mirror pair C+- is there and both of it stable, and none of the point's
    attractors is chaotic: elsewhere there is no side to be captured on, or the branches wander on the chaotic set, and the
    two rows say ``applies`` False and nothing more. A branch is captured when it stays within ``capture_fraction`` of the pair's distance from one of the
    pair for the whole last block (``block_time_units``); one that merely ends near it is not (in the bistable window, an
    orbit on the coexisting chaotic set). The clock of ``tau_exit`` starts when the branch is ``exit_radius`` (readout units)
    from the origin.

    ``fps`` and ``attractors`` are the census and the attractors of the point (:func:`rcbif.multistart.measure_point`),
    ``cfg`` the classifier's ``separatrix`` entry. Nothing here feeds the classification: it is a separate rollout. Returns one row per branch, or none when the
    origin is absent or still stable.
    """
    origin = next((f for f in fps if f["class"] == "origin"), None)
    if origin is None:
        return []
    dirs = multistart.unstable_directions(model, origin["state"], limit=1)
    if not dirs:
        return []
    pair = [f for f in fps if f["class"] == "mirror pair"]
    stable_pair = len(pair) >= 2 and all(f["stable"] for f in pair)
    chaos = any(a["label"] == "chaotic" for a in attractors)
    if not stable_pair or chaos:  # outside the method's domain: no stable side to land on, or chaos to wander on
        return [{"branch": branch, "applies": False} for branch in "+-"]
    delta = float(cfg["delta"])
    exit_radius = float(cfg["exit_radius"])
    dt = float(model.dt)
    steps = int(round(float(cfg["horizon_time_units"]) / dt))
    block = max(1, int(round(float(cfg["block_time_units"]) / dt)))
    mirror = np.array([f["readout"] for f in pair], float)
    radius0 = float(cfg["capture_fraction"]) * float(np.linalg.norm(mirror[0] - mirror[1]))
    # the two starts: the origin moved by delta along its unstable direction, one way and the other. The sign of the direction
    # (an eigenvector) is arbitrary, so it is turned to point towards larger x: the first start is the branch '+'
    towards_plus = dirs[0] if model.readout(dirs[0][None, :])[0, 0] > 0 else -dirs[0]
    starts = np.stack([origin["state"] + delta * towards_plus, origin["state"] - delta * towards_plus])
    chunks, state, done = [], starts, 0
    while done < steps:
        k = min(block, steps - done)
        res = model.rollout(state, k)
        chunk = np.asarray(res["observations"])
        chunks.append(chunk)
        state = np.asarray(res["final_states"])
        done += k
        dead = ~np.all(np.isfinite(chunk[-1]), axis=1)
        d = np.linalg.norm(chunk[:, :, None, :] - mirror[None, None, :, :], axis=3).min(axis=2)
        near = np.all(d <= radius0, axis=0)
        if np.all(near | dead):
            break
    obs = np.concatenate(chunks)
    here = np.asarray(origin["readout"], float)
    rows = []
    for j, branch in enumerate("+-"):
        orbit = obs[:, j, :]
        finite = np.all(np.isfinite(orbit), axis=1)
        n = int(np.argmin(finite)) if not finite.all() else orbit.shape[0]
        orbit = orbit[:n]
        side0 = float(np.sign(orbit[0, 0] - here[0])) if n else float("nan")
        row = {
            "branch": branch,
            "applies": True,
            "delta": delta,
            "steps": n,
            "start_side": side0,
            "diverged": bool(n < obs.shape[0]),
            "horizon": float(obs.shape[0] * dt),
        }
        settled, tau, cut = False, float("nan"), n
        if n:
            far = np.flatnonzero(
                np.min(np.linalg.norm(orbit[:, None, :] - mirror[None, :, :], axis=2), axis=1) > radius0
            )
            if far.size == 0 or far[-1] < n - block:  # within the radius for the whole last block: captured
                settled = True
                tau = float((far[-1] + 1) * model.dt) if far.size else 0.0
                cut = min(n, far[-1] + 2) if far.size else n
        sides = np.array([])
        if cut > 8:
            _, points = section(orbit[:cut], channel)
            sides = np.sign(points[:, 0] - here[0]) if points.size else np.array([])
        row["n_maxima"] = int(sides.size)
        row["first_side"] = float(sides[0]) if sides.size else float("nan")
        row["first_return"] = (
            "" if not sides.size or not np.isfinite(side0) else ("same" if sides[0] == side0 else "opposite")
        )
        row["lobe_switches"] = int(np.count_nonzero(np.diff(sides) != 0)) if sides.size > 1 else 0
        out = np.flatnonzero(np.linalg.norm(orbit - here, axis=1) > exit_radius) if n else np.array([], int)
        t_exit = float(out[0] * dt) if out.size else float("nan")
        row["settled"], row["tau"] = settled, tau
        row["t_exit"] = t_exit
        row["tau_exit"] = float(tau - t_exit) if (settled and np.isfinite(t_exit)) else float("nan")
        row["captured_side"] = "" if not settled else ("+" if orbit[-1, 0] > here[0] else "-")
        row["captured_same_side"] = (
            ""
            if not settled or not np.isfinite(side0)
            else ("same" if np.sign(orbit[-1, 0] - here[0]) == side0 else "opposite")
        )
        rows.append(row)
    return rows


# the reach of a target that rests on the origin (rho < 1) is 0; the thresholds are fractions of the reach and need a positive one
REACH_FLOOR = 1e-3


def _measure(setup: Setup, model, starts, seeds):
    """A model at one point, read by the one procedure (:func:`rcbif.multistart.measure_point`, the settings of classifier.json),
    with the two branches of the origin's unstable manifold (:func:`separatrix_branches`) and the model's reach."""
    out = multistart.measure_point(
        model,
        starts,
        setup.windows,
        setup.th,
        setup.channel,
        seeds,
        keep_tails=1,
        transient_steps=setup.transient_steps,
        namer=namer(model.reach, setup.th),
    )
    out["separatrix"] = (
        separatrix_branches(model, out["fixed_points"], out["attractors"], setup.channel, setup.separatrix)
        if setup.separatrix
        else []
    )
    out["reach"] = float(model.reach)
    return out


def measure_gain(setup: Setup, loop):
    """The model of one sample at its feedback gain (``loop.eps``), from ``n_starts`` of its training states. Newton starts from
    the origin of state space, the linearised guess and four of the starts."""
    starts = even_rows(loop.training_states, setup.n_starts)
    seeds = [np.zeros(loop.size), analysis.linear_seed(loop.matrix(), loop.bias)]
    seeds += list(even_rows(starts, min(4, len(starts))))
    return _measure(setup, loop, starts, seeds)


def measure_line(setup: Setup, res, WA, WB, rA, rB, rho, starts, reach, T):
    """The mixture (1 - s) Phi_A + s Phi_B at rho(s) = rho, from ``starts`` (training states of the two). Newton starts from the
    origin of state space, four of the starts, and the states the reservoir reaches by listening to each of the target's
    equilibria at rho (a constant input, for the records' warm-up length)."""
    s = (rho - rA) / (rB - rA)
    loop = CloopMix(
        res,
        [WA, WB],
        [1.0 - s, s],
        dt=setup.dt,
        th=setup.th,
        reach=reach,
        le_steps=setup.windows.le_steps,
        training_series=T,
    )
    seeds = [np.zeros(loop.size)]
    seeds += list(even_rows(starts, min(4, len(starts))))
    seeds += [listen_seed(res, v, setup.warm) for v in setup.system(rho).equilibria().values()]
    return _measure(setup, loop, starts, seeds)


def measure_truth(setup: Setup, rho):
    """The target at rho, from ``n_starts`` states of its records. No Newton seeds: its fixed points are its equilibria."""
    U = np.vstack([u[setup.warm :] for u in records(setup, rho)])
    ref = ReferenceMap(
        system=setup.system(rho),
        dt=setup.dt,
        substeps=setup.substeps,
        reach=max(reach_of(U), REACH_FLOOR),
        training_series=U,
    )
    return _measure(setup, ref, even_rows(U, setup.n_starts), [])


def point_row(out, x):
    """One measured point: the rank-1 / rank-2 reading (for a fixed point, its name), the counts, the reach, the fixed points (class,
    stability, the moduli of the three leading multipliers and the leading one itself). Returns the row, the z maxima of the rank-1
    attractor and its tail."""
    p = out["point"]
    fps = []
    for f in out["fixed_points"]:
        mu = np.asarray(f["multipliers"])
        mu = mu[np.argsort(-np.abs(mu))][:3]
        fps.append(
            {
                "class": f["class"],
                "readout": [float(v) for v in np.atleast_1d(f["readout"])],
                "stable": bool(f["stable"]),
                "saturation": float(f["saturation"]),
                "mods": [float(v) for v in np.abs(mu)],
                "pair_mod": float(np.abs(mu[np.abs(mu.imag) > 1e-9][0])) if np.any(np.abs(mu.imag) > 1e-9) else None,
                "mu1": [float(mu[0].real), float(mu[0].imag)],
            }
        )
    row = {
        "x": float(x),
        "label": p["rank1_label"],
        "fixed_point_class": p.get("rank1_fixed_point_class") if p["rank1_label"] == "fixed point" else None,
        "period": p.get("rank1_period"),
        "lambda1": p.get("rank1_lambda1"),
        "lambda2": p.get("rank1_lambda2"),
        "lambda3": p.get("rank1_lambda3"),
        "rank2_label": p.get("rank2_label"),
        "n_attractors": p["n_attractors"],
        "n_starts": p["n_starts"],
        "n_diverged": p["n_diverged"],
        "n_saturated": p["n_saturated"],
        "reach": float(out["reach"]),
        "fixed_points": fps,
    }
    return row, out["section"], (out["tails"][0] if out["tails"] else None)


# ------------------------------------------------------------------------------------------------------------- events
def follow_pair(rows, k, pair, pair_judged, saturation):
    """Follow the two new fixed points of :func:`origin_losses` up the sweep from row ``k`` -- each to the unsaturated fixed point other
    than the origin on its side of x = 0 nearest to where it was -- to the first row where the larger reaches ``pair_judged`` of the reach
    (just past the loss the pair is small, and a model's fixed small breach of x -> -x looks large beside it), or to the last row it can
    be followed to. Returns that row's x and the pair there."""
    at = rows[k]["x"]
    for j in range(k, len(rows)):
        if j > k:
            nxt = []
            for p in pair:
                c = [
                    np.asarray(q["readout"], float)
                    for q in rows[j]["fixed_points"]
                    if q["class"] != "origin"
                    and q["saturation"] <= saturation
                    and np.sign(q["readout"][0]) == np.sign(p[0])
                ]
                if not c:
                    return at, pair
                nxt.append(min(c, key=lambda v: float(np.max(np.abs(v - p)))))
            pair, at = nxt, rows[j]["x"]
        if max(float(np.max(np.abs(p))) for p in pair) >= pair_judged * float(rows[j]["reach"]):
            break
    return at, pair


def origin_losses(rows, lead, pair_judged, mirror_tol, saturation):
    """Every grid interval, scanning upward, over which the origin loses stability (its leading multiplier's modulus through 1), and
    how: the leading multiplier at the upper point (real positive, real negative or complex), the interpolated crossing, and the new
    fixed points next to the origin -- at the upper point, the (at most two) unsaturated fixed points other than the origin that lie
    nearer to it than any fixed point other than the origin did at the lower point (distance: the largest coordinate of the
    difference of the readouts), with name, stability and readout. ``kind``: 'pitchfork' -- a real positive multiplier and two new
    fixed points on opposite sides of x = 0 that, followed up the sweep to where the pair reaches ``pair_judged`` of the reach
    (:func:`follow_pair`; ``judged_at``), are mirror images of each other within ``mirror_tol`` of the pair's size (``pair_size``, the
    largest coordinate of either; ``pair_asymmetry``, the largest coordinate of the difference between one and the other's mirror
    image over the pair's size); 'asymmetric pitchfork' -- the same, not mirror images (the model breaks x -> -x); 'real, one-sided'
    -- a real positive multiplier otherwise; 'flip' / 'Hopf' for a real negative / complex one."""

    def others(r, origin):
        o = np.asarray(origin["readout"], float)
        return sorted(
            (
                (float(np.max(np.abs(np.asarray(q["readout"], float) - o))), i, q)
                for i, q in enumerate(r["fixed_points"])
                if q is not origin and q["class"] != "origin" and q["saturation"] <= saturation
            ),
            key=lambda v: v[:2],
        )

    out = []
    for i, (r0, r1) in enumerate(zip(rows[:-1], rows[1:])):
        f0, f1 = lead(r0, "origin"), lead(r1, "origin")
        if not (f0 and f1 and f0["mods"][0] < 1.0 <= f1["mods"][0]):
            continue
        re, im = f1["mu1"]
        m0, m1 = f0["mods"][0], f1["mods"][0]
        mult = "complex" if abs(im) > 1e-9 else ("real positive" if re > 0 else "real negative")
        before = others(r0, f0)
        d0 = before[0][0] if before else np.inf
        new = [q for d, _, q in others(r1, f1) if d < d0][:2]
        sides = sorted(float(np.sign(q["readout"][0])) for q in new)
        judged = {}
        if mult == "complex":
            kind = "Hopf"
        elif mult == "real negative":
            kind = "flip"
        elif len(new) == 2 and sides == [-1.0, 1.0]:
            at, (a, b) = follow_pair(
                rows, i + 1, [np.asarray(q["readout"], float) for q in new], pair_judged, saturation
            )
            size = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
            asym = float(np.max(np.abs(a - np.array([-b[0], -b[1], b[2]])))) / size
            kind = "pitchfork" if asym < mirror_tol else "asymmetric pitchfork"
            judged = {"judged_at": at, "pair_size": round(size, 4), "pair_asymmetry": round(asym, 4)}
        else:  # a real multiplier through +1 without a mirror pair, one on each side
            kind = "real, one-sided"
        out.append(
            {
                "between": [r0["x"], r1["x"]],
                "x": round(r0["x"] + (1.0 - m0) * (r1["x"] - r0["x"]) / (m1 - m0), 4),
                "multiplier": mult,
                "kind": kind,
                **judged,
                "new_fixed_points": [
                    {"class": q["class"], "stable": q["stable"], "readout": [round(v, 4) for v in q["readout"]]}
                    for q in new
                ],
            }
        )
    return out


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


def full_events(rows, pair_judged, mirror_tol, saturation):
    """The events along the sweep, read off the census and the labels: where the origin is stable and where it loses stability (its
    leading multiplier through 1; how, :func:`origin_losses` -- the pitchfork), where the mirror pair C+- appears and where its complex
    pair crosses the unit circle (Hopf), and where the rank-1 label first becomes chaotic and first leaves the target (diverged /
    saturated), scanning upward; between which grid points each of the origin's two unstable branches starts to be captured on
    the other side (``homoclinic_+``, ``homoclinic_-``; ``homoclinic``: the intervals of either); the label and, for a fixed
    point, the name of the rank-1 attractor at every grid point."""
    ev = {}

    def lead(r, cls):
        f = [q for q in r["fixed_points"] if q["class"] == cls and q["saturation"] <= saturation]
        return f[0] if f else None

    o = [(r["x"], lead(r, "origin")) for r in rows]
    o = [(x, f["mods"][0]) for x, f in o if f]
    ev["origin_unstable"] = next((x1 for (x0, m0), (x1, m1) in zip(o[:-1], o[1:]) if m0 < 1.0 <= m1), None)
    ev["origin_stable"] = runs_of([x for x, m in o if m < 1.0])
    ev["origin_losses"] = origin_losses(rows, lead, pair_judged, mirror_tol, saturation)
    pf = next((d for d in ev["origin_losses"] if d["kind"] in ("pitchfork", "asymmetric pitchfork")), None)
    ev["pitchfork"] = pf["x"] if pf else None
    ev["pitchfork_asymmetry"] = pf["pair_asymmetry"] if pf else None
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

    for name, sign in (("C+", 1.0), ("C-", -1.0)):
        h = [(r["x"], member(r, sign)) for r in rows]
        h = [(x, f["pair_mod"]) for x, f in h if f]
        ev[f"hopf_{name}"] = [
            round(x0 + (1.0 - m0) * (x1 - x0) / (m1 - m0), 4)
            for (x0, m0), (x1, m1) in zip(h[:-1], h[1:])
            if (m0 - 1.0) * (m1 - 1.0) < 0
        ]
    ev["hopf"] = sorted(ev["hopf_C+"] + ev["hopf_C-"])
    ev["chaos_from"] = next((r["x"] for r in rows if r["label"] == "chaotic"), None)
    ev["leaves_from"] = next(
        (
            r["x"]
            for r in rows
            if r["label"] in ("diverged", "saturated")
            and r["x"] > (ev["chaos_from"] if ev["chaos_from"] is not None else -1e9)
        ),
        None,
    )
    # between which grid points the origin's unstable branch starts to be captured on the other side: read within each stretch of the
    # separatrix method's domain (the model's own C+- both stable), never across a grid point outside it, so that a pair that is stable
    # again above the chaos is not compared with the pair below it. Each branch is read on its own (a model that breaks x -> -x
    # flips them at different places); ``homoclinic`` holds the intervals of either
    for branch in "+-":
        flips, last = [], None  # last: (x, side) of the latest captured branch in the current stretch
        for r in rows:
            b = {q["branch"]: q for q in r.get("separatrix", [])}.get(branch)
            if b is None or not b.get("applies"):
                last = None
                continue
            side = b.get("captured_same_side")
            # in the domain but not captured (a long transient, or the bistable window)
            if side not in ("same", "opposite"):
                continue
            if last is not None and last[1] != side:
                flips.append([last[0], r["x"]])
            last = (r["x"], side)
        ev[f"homoclinic_{branch}"] = flips
    ev["homoclinic"] = [list(f) for f in sorted({tuple(f) for f in ev["homoclinic_+"] + ev["homoclinic_-"]})]
    ev["labels"] = [[r["x"], r["label"]] for r in rows]
    ev["fixed_point_class"] = [[r["x"], r["fixed_point_class"]] for r in rows if r["label"] == "fixed point"]
    return ev
