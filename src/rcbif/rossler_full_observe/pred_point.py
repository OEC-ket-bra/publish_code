"""Fig. 2, one prediction point of the (a, c) plane, read by :func:`rcbif.multistart.measure_point`, the same way for every model.

* :func:`measure_truth_point`: the target at (a, c), from states of its record (where the record leaves, only the census of
  the equilibria is taken, and the label is 'fixed point' if one of them is stable, else 'diverged');
* :func:`measure_mixture_point`: the barycentric mixture of the triangle's three training-point models
  (:class:`rcbif.rossler_full_observe.train_point.Triangle`) at (a, c), from states evenly spread over each vertex's training
  states, the same number from every vertex (``starts_per_vertex``);
* the fixed points are named by the target's equilibria (:func:`namer`): P1 (outer, x near c) and P2 (inner, the one the
  attractor winds around); :func:`fixed_point_summary` is the census entry standing for one of them, with its stability and
  multipliers (the Hopf curves of the plane are where the complex pair crosses the unit circle).
"""

from __future__ import annotations

import numpy as np

from rcbif import multistart
from rcbif.classify import reach_of
from rcbif.multistart import even_rows
from rcbif.reference_map import ReferenceMap
from rcbif.rossler_full_observe.setup import Setup
from rcbif.run_reservoir import listen_seed
from rcbif.systems import stable_equilibria
from rcbif.target_box import extent_columns

# the reach a point of the target whose record leaves is read with: it has no training rows to take a reach from, so the step of
# the Jacobian's central differences and the namer's distance are absolute (in the target's units)
LEAVING_RECORD_REACH = 1.0
# Newton also starts from this many of the rollout starts, evenly spread over them: a few states on the data's orbits, besides
# the origin and the states that stand for the target's equilibria
NEWTON_TRAINING_STARTS = 4


def namer(setup: Setup, a, c, reach):
    """Names a fixed point of a model of the point (a, c) by the target's equilibrium it stands for: 'P2' (inner), 'P1' (outer),
    or 'other'. A fixed point is tried against P2 first, then P1, and takes the first name whose equilibrium it is nearer to than
    ``equilibrium_fraction`` of the reach and to which no other fixed point of the census is nearer; so a name goes to one fixed
    point only (unless two are at exactly the same distance). Near the fold, where P1 and P2 are close, one fixed point can be
    the nearest to both: it takes P2, and no fixed point is named P1."""
    eq = setup.system(a, c).equilibria()  # none before the saddle-node c^2 = 4ab

    def name(readout, others):
        r = np.asarray(readout, float)
        for nm, key in (("P2", "inner"), ("P1", "outer")):
            if key not in eq:
                continue
            distance = float(np.linalg.norm(r - eq[key]))
            nearest = all(float(np.linalg.norm(np.asarray(o, float) - eq[key])) >= distance for o in others)
            if distance < setup.th.equilibrium_fraction * reach and nearest:
                return nm
        return "other"

    return name


def fixed_point_summary(fps, name):
    """The census entry named ``name`` (P1 / P2) as columns of plane.csv: found, stable, the modulus and argument of its complex
    pair and its real multiplier, both read among its three multipliers of largest modulus (the target has three; a loop has one
    per reservoir unit), and its readout. Without such an entry, only ``<name>_found`` (False)."""
    cand = [f for f in fps if f["class"] == name]
    if not cand:
        return {f"{name}_found": False}
    f = cand[0]
    mu = np.asarray(f["multipliers"])
    mu = mu[np.argsort(-np.abs(mu))][:3]
    cp = mu[np.abs(mu.imag) > 1e-9]
    re = mu[np.abs(mu.imag) <= 1e-9]
    r = np.atleast_1d(f["readout"])
    return {
        f"{name}_found": True,
        f"{name}_stable": bool(f["stable"]),
        f"{name}_pair_mod": float(np.abs(cp[0])) if cp.size else None,
        f"{name}_pair_arg": float(abs(np.angle(cp[0]))) if cp.size else None,
        f"{name}_real": float(re.real[np.argmax(np.abs(re))]) if re.size else None,
        f"{name}_x": float(r[0]),
        f"{name}_y": float(r[1]),
        f"{name}_z": float(r[2]),
    }


def point_row(out, a, c):
    """One measured point: the rank-1 / rank-2 reading, the counts, the P1 / P2 census entries and the extent of its attractors
    (<axis>_min, <axis>_max: the target's make the box its models are held to, :mod:`rcbif.target_box`); and, separately, the rank-1
    attractor's end state (for the long sections), the x maxima of its tail (for the bifurcation diagrams) and the tail itself, in
    (x, y, z) (for the panels of the orbits; None where no orbit settled)."""
    p = out["point"]
    row = {
        "a": float(a),
        "c": float(c),
        "label": p["rank1_label"],
        "period": p.get("rank1_period"),
        "lambda1": p.get("rank1_lambda1"),
        "lambda2": p.get("rank1_lambda2"),
        "lambda3": p.get("rank1_lambda3"),
        "rank2_label": p.get("rank2_label"),
        "n_attractors": p["n_attractors"],
        "n_starts": p["n_starts"],
        "n_diverged": p["n_diverged"],
        "n_extensions": p.get("rank1_n_extensions"),
        **fixed_point_summary(out["fixed_points"], "P2"),
        **fixed_point_summary(out["fixed_points"], "P1"),
        **extent_columns(out["extent"]),
    }
    end = out["attractors"][0].get("end_state") if out["attractors"] else None
    sec = out["section"]
    tail = out["tails"][0] if out["tails"] else None
    return row, end, sec, tail


def measure_truth_point(setup: Setup, a, c):
    """The target at (a, c), read by measure_point from ``n_starts`` states evenly spread over the training rows of its record
    (:meth:`rcbif.rossler_full_observe.setup.Setup.record`); the reach of those rows is the scale of the classifier's thresholds
    and of the namer. Returns the row of plane.csv and the arrays of :func:`point_row`.

    Where the record leaves (it is None) there are no rows to read the point from: only the census of the target's equilibria is
    taken (:meth:`rcbif.reference_map.ReferenceMap.fixed_points`), and the label is 'fixed point' if one of them is stable (an
    attractor the record does not reach), else 'diverged'. With no rows there is no reach either: the census is taken with
    ``LEAVING_RECORD_REACH`` (1.0), so the step of the Jacobian's central differences (``FD_DELTA`` x the reach) and the namer's
    distance (``equilibrium_fraction`` x the reach) are absolute, in the target's units. Such a row has ``record`` = leaves and
    holds the label, the number of stable equilibria (``n_attractors``) and the census entries only: none of the reading's other
    columns (period, exponents, rank-2 label, counts of starts and extensions) and no extent columns (<axis>_min, <axis>_max: the
    point adds nothing to the box of the models); it has no end state, an empty section and no tail."""
    u = setup.record(a, c)
    if u is None:
        fps = ReferenceMap(
            system=setup.system(a, c), dt=setup.dt, substeps=setup.substeps, reach=LEAVING_RECORD_REACH
        ).fixed_points()
        nm = namer(setup, a, c, LEAVING_RECORD_REACH)
        for f in fps:
            f["class"] = nm(f["readout"], [g["readout"] for g in fps if g is not f])
            f["stable"] = bool(f["max_modulus"] < 1.0)
        # a stable equilibrium the record does not reach is the point's attractor
        stable = [f for f in fps if f["stable"]]
        row = {
            "a": float(a),
            "c": float(c),
            "label": "fixed point" if stable else "diverged",
            "n_attractors": len(stable),
            "record": "leaves",
            **fixed_point_summary(fps, "P2"),
            **fixed_point_summary(fps, "P1"),
        }
        return row, None, np.zeros(0), None
    w, n = setup.warm, setup.rows
    train = u[w : w + n]
    reach = reach_of(train)
    ref = ReferenceMap(
        system=setup.system(a, c),
        dt=setup.dt,
        substeps=setup.substeps,
        reach=reach,
        training_series=train,
    )
    out = multistart.measure_point(
        ref,
        even_rows(train, setup.n_starts),
        setup.windows,
        setup.th,
        setup.channel,
        [],  # no seeds: the target's fixed points are its equilibria
        namer=namer(setup, a, c, reach),
        keep_tails=1,
    )
    return point_row(out, a, c)


def measure_mixture_point(tri, a, c, bounds):
    """The triangle's mixture at (a, c) (``tri``: :class:`rcbif.rossler_full_observe.train_point.Triangle`), read by measure_point
    from the training starts. Newton starts from the origin of state space, ``NEWTON_TRAINING_STARTS`` of the starts, and the
    states the reservoir reaches by listening to each of the target's equilibria at (a, c) (a constant input, for the records'
    warm-up length). Orbits also start from the states the reservoir reaches by listening to each of the target's stable
    equilibria at (a, c). The model is held to ``bounds`` (:class:`rcbif.target_box.Box`: the target's extent over the run's part
    of the plane). Returns the row of plane.csv (with the mixture's weights at (a, c), the sum of their moduli and whether (a, c)
    lies inside the triangle) and the arrays of :func:`point_row`."""
    setup = tri.setup
    loop = tri.loop(a, c)
    stable = stable_equilibria(setup.system(a, c))
    seeds = [np.zeros(loop.size)]
    seeds += list(even_rows(tri.starts, min(NEWTON_TRAINING_STARTS, len(tri.starts))))
    seeds += [listen_seed(tri.res, v, setup.warm) for v in setup.system(a, c).equilibria().values()]
    out = multistart.measure_point(
        loop,
        tri.starts,
        setup.windows,
        setup.th,
        setup.channel,
        seeds,
        namer=namer(setup, a, c, tri.reach),
        keep_tails=1,
        bounds=bounds,
        eq_starts=[listen_seed(tri.res, v, setup.warm) for v in stable],
    )
    row, end, sec, tail = point_row(out, a, c)
    w = tri.weights(a, c)
    row.update(
        w0=float(w[0]),
        w1=float(w[1]),
        w2=float(w[2]),
        sum_abs_w=float(np.abs(w).sum()),
        # inside the triangle: no weight below zero, to rounding
        inside=bool(np.all(w >= -1e-12)),
    )
    return row, end, sec, tail
