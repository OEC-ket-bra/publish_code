"""The Lorenz route, one point of a sweep: a model or the target read by :func:`rcbif.multistart.measure_point` with the
settings of classifier.json, the same way for every model, and the reading as a row.

* :func:`read_point` -- a model (a closed loop, or the target's map) from its starts: the census of fixed points with their
  names (:func:`rcbif.lorenz_route.names.namer`: C+- by the target's own C+- where it is known, by geometry along the gain),
  the attractors and their labels, where the orbits that leave each unstable fixed point go (:func:`leads_to`), and the two
  branches of the origin's unstable manifold (:mod:`rcbif.lorenz_route.separatrix`);
* :func:`read_target` -- the same for the target, or the gain's reference, from states of a record of it;
* :func:`point_row` -- a reading as the row the events are read off and the tables are written from;
* :func:`abs_x_maxima` -- the maxima of |x| on an orbit: the ordinate of the diagram of a loop that reads out x alone (Fig. 3),
  over which the target is laid too.

``setup`` is the figure's (:class:`rcbif.lorenz_full_observe.setup.Setup`, :class:`rcbif.lorenz_partial_observe.setup.Setup`):
its windows, thresholds, section channel, long-transient test and separatrix settings.
"""

from __future__ import annotations

import time
from functools import partial

import numpy as np

from rcbif import analysis, multistart
from rcbif.classify import reach_of, section
from rcbif.lorenz_route.names import namer, target_pair_offset
from rcbif.lorenz_route.separatrix import separatrix_branches
from rcbif.multistart import even_rows
from rcbif.reference_map import ReferenceMap
from rcbif.target_box import extent_columns

# a guard: the thresholds are fractions of the reach and need a positive one. A record at rest would have reach 0; the target's
# records start away from its equilibria and still move after the warm-up, so this never binds on the runs here
REACH_FLOOR = 1e-3


def leads_to(k, fixed_point, attractors, tails, x_origin):
    """Where the orbits started along the unstable directions of the census's fixed point number ``k`` ended
    (:func:`rcbif.multistart.measure_point` starts two orbits along each): the labels of the attractors they reached, and
    whether one of those is a periodic orbit around that fixed point -- one whose x stays on the fixed point's side of the
    origin's (``x_origin``). Returns (the labels joined by '|', whether a cycle surrounds it): (None, None) for a stable
    fixed point; ('', False) for an unstable one from which no orbit reached an attractor -- every one of them left the
    target, or none was started (a saturated fixed point, or one found from an orbit's end)."""
    if fixed_point["stable"]:
        return None, None
    side = np.sign(float(np.atleast_1d(fixed_point["readout"])[0]) - x_origin)
    labels, cycle = [], False
    for a, tail in zip(attractors, tails):
        if f"fp{k}" not in a["started_from"].split(","):
            continue
        labels.append(a["label"])
        x = np.asarray(tail, float)[:, 0] - x_origin
        if a["label"].startswith("period-") and side != 0 and np.all(np.sign(x) == side):
            cycle = True
    return "|".join(sorted(set(labels))), cycle


def abs_x_maxima(tail):
    """The maxima of |x| along an orbit (x is its first coordinate), refined as every section of the repository
    (:func:`rcbif.classify.section`); none for no orbit. The two wings of the Lorenz attractor fold onto each other."""
    if tail is None:
        return np.zeros(0, np.float32)
    return section(np.abs(np.asarray(tail, float)[:, :1]), 0)[0].astype(np.float32)


def origin_geometry(model, fps, starts):
    """Where every fixed point of the census lies from the origin, in the model's own state space: ``origin_distance`` (the
    norm of the difference of the states, over ``state_scale``) and ``side`` (+1 or -1: the sign of that difference along the
    origin's leading eigenvector -- its real part --, the direction its pitchfork pair is born along; 0 for the origin
    itself). ``state_scale`` is the largest per-coordinate extent of the starts (training states). Nothing is recorded without
    an origin. Returns ``state_scale``."""
    S = np.asarray(starts, float)
    scale = max(float(np.max(np.ptp(S, axis=0))) if S.shape[0] > 1 else 0.0, 1e-12)
    origin = next((f for f in fps if f["class"] == "origin"), None)
    if origin is None:
        return scale
    vals, vecs = np.linalg.eig(analysis.jacobian(model, origin["state"]))
    lead = np.real(vecs[:, int(np.argmax(np.abs(vals)))])
    lead /= max(float(np.linalg.norm(lead)), 1e-300)
    for f in fps:
        d = np.asarray(f["state"], float) - np.asarray(origin["state"], float)
        f["origin_distance"] = float(np.linalg.norm(d)) / scale
        f["side"] = 0 if f is origin else int(np.sign(float(d @ lead)) or 1)
    return scale


def read_point(setup, model, starts, seeds, rho=None, bounds=None, eq_starts=None, target_system=None):
    """A model at one point, read by :func:`rcbif.multistart.measure_point` with the settings of classifier.json, the same way
    for every model, with, for every unstable fixed point, where the orbits that leave it go (:func:`leads_to`), the two
    branches of the origin's unstable manifold (:func:`separatrix_branches`), where each fixed point lies from the origin in
    state space (:func:`origin_geometry`) and the model's reach.

    ``rho`` (None for a model along the gain): the fixed points are named against the C+- of ``target_system`` -- the Lorenz
    system at ``rho`` when None (along rho, the target at this point) --, C+- being the fixed point nearest it, within its range
    (:func:`rcbif.lorenz_route.names.target_pair_offset`, ``target_pair_fraction``); with ``rho`` None the names are by
    geometry. ``bounds``: where an orbit has left the target (:class:`rcbif.target_box.Box` for a model of the target; None for
    the target itself); ``eq_starts``, states standing for the target's stable equilibria
    (:func:`rcbif.multistart.measure_point`)."""
    pair_offset = None
    if rho is not None:
        system = setup.system(rho) if target_system is None else target_system
        pair_offset = partial(
            target_pair_offset,
            target_plus=system.equilibria().get("C+"),
            fraction=setup.th.target_pair_fraction,
        )
    out = multistart.measure_point(
        model,
        starts,
        setup.windows,
        setup.th,
        setup.channel,
        seeds,
        keep_tails=None,  # the tail of every attractor: where the orbits from the fixed points went is read off them
        transient_steps=setup.transient_steps,
        namer=namer(model.reach, setup.th, pair_offset),
        bounds=bounds,
        eq_starts=eq_starts,
    )
    origin = next((f for f in out["fixed_points"] if f["class"] == "origin"), None)
    x_origin = 0.0 if origin is None else float(np.atleast_1d(origin["readout"])[0])
    for k, f in enumerate(out["fixed_points"]):
        f["leads_to"], f["cycle_around"] = leads_to(k, f, out["attractors"], out["tails"], x_origin)
    out["tails"] = out["tails"][:1]  # the rank-1 attractor's is what the figures draw
    out["separatrix"] = separatrix_branches(
        model, out["fixed_points"], setup.channel, setup.separatrix, setup.windows, setup.th, bounds
    )
    out["state_scale"] = origin_geometry(model, out["fixed_points"], starts)
    out["reach"] = float(model.reach)
    return out


def read_target(setup, system, record):
    """The target ``system`` read as a model is (:func:`read_point`), on its time-dt map
    (:class:`rcbif.reference_map.ReferenceMap`), from ``setup.n_starts`` states of ``record`` (a series of the target there;
    its extent is the reach, at least :data:`REACH_FLOOR`). No Newton seeds: its fixed points are its equilibria, and its
    mirror pair is named against its own C+- (the gain's reference, :class:`rcbif.systems.LorenzEuler`, against its own)."""
    ref = ReferenceMap(
        system=system,
        dt=setup.dt,
        substeps=setup.substeps,
        reach=max(reach_of(record), REACH_FLOOR),
        training_series=record,
    )
    return read_point(setup, ref, even_rows(record, setup.n_starts), [], rho=system.rho, target_system=system)


def point_row(out, x, moving_eigs, t0):
    """One measured grid point ``x`` (``out``, :func:`read_point`) as a row: the rank-1 / rank-2 reading (for a fixed point, its
    name), the labels of all its attractors in rank order, the counts, the reach, the fixed points (class, stability, the
    moduli of the three leading multipliers and the leading one itself, where the orbits that leave it go, and -- for the
    events, not written to the tables -- its state, its distance from the origin in state space and its side,
    :func:`origin_geometry`), the extent of its attractors (<axis>_min, <axis>_max: the target's make the box its models are
    held to, :mod:`rcbif.target_box`), the eigenvalues training moves (``moving_eigs``, the root locus; none for the target),
    the seconds since ``t0`` and the separatrix rows, each with its x. Returns the row, the maxima of the section channel on the
    rank-1 attractor and its tail."""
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
                "leads_to": f["leads_to"],
                "cycle_around": f["cycle_around"],
                "state": np.asarray(f["state"], float),
                "origin_distance": f.get("origin_distance"),
                "side": f.get("side"),
            }
        )
    if p["rank1_label"] == "fixed point":
        fixed_point_class = p.get("rank1_fixed_point_class")
    else:  # every other rank-1 label (chaotic, period-k, torus, unresolved, diverged): no fixed point to name
        fixed_point_class = None
    row = {
        "x": float(x),
        "label": p["rank1_label"],
        "fixed_point_class": fixed_point_class,
        "period": p.get("rank1_period"),
        "lambda1": p.get("rank1_lambda1"),
        "lambda2": p.get("rank1_lambda2"),
        "lambda3": p.get("rank1_lambda3"),
        "rank2_label": p.get("rank2_label"),
        "labels": "|".join(a["label"] for a in out["attractors"]),
        "n_attractors": p["n_attractors"],
        "n_starts": p["n_starts"],
        "n_diverged": p["n_diverged"],
        "reach": float(out["reach"]),
        "state_scale": float(out["state_scale"]),
        **extent_columns(out["extent"]),
        "fixed_points": fps,
    }
    row["moving_eigs"] = [complex(v) for v in moving_eigs]
    row["seconds"] = round(time.time() - t0, 1)
    row["separatrix"] = [dict(r, x=float(x)) for r in out.get("separatrix", [])]
    return row, out["section"], (out["tails"][0] if out["tails"] else None)
