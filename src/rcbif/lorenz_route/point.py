"""The Lorenz route, one point of a sweep: a model or the target read by the one procedure
(:func:`rcbif.multistart.measure_point`, the settings of classifier.json), and the reading as a row.

* :func:`read_point` -- a model (a closed loop, or the target's map) from its starts: the census of fixed points with their
  geometric names (:func:`rcbif.lorenz_route.names.namer`), the attractors and their labels, and the two branches of the origin's
  unstable manifold (:mod:`rcbif.lorenz_route.separatrix`);
* :func:`read_target` -- the same for the target at a rho, from states of a record of it;
* :func:`point_row` -- a reading as the row the events are read off and the tables are written from.

``setup`` is the figure's (:class:`rcbif.lorenz_full_observe.setup.Setup`, :class:`rcbif.lorenz_partial_observe.setup.Setup`):
its windows, thresholds, section channel, long-transient test and separatrix settings.
"""

from __future__ import annotations

import numpy as np

from rcbif import multistart
from rcbif.lorenz_route.names import namer
from rcbif.lorenz_route.separatrix import separatrix_branches
from rcbif.reference_map import ReferenceMap
from rcbif.run_reservoir import even_rows, reach_of

# the reach of a target that rests on the origin (rho < 1) is 0; the thresholds are fractions of the reach and need a positive one
REACH_FLOOR = 1e-3


def read_point(setup, model, starts, seeds):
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
    out["separatrix"] = separatrix_branches(
        model, out["fixed_points"], setup.channel, setup.separatrix, setup.windows, setup.th
    )
    out["reach"] = float(model.reach)
    return out


def read_target(setup, system, record):
    """The target ``system`` read by the same procedure on its time-dt map (:class:`rcbif.reference_map.ReferenceMap`), from
    ``setup.n_starts`` states of ``record`` (a series of the target there; its extent is the reach). No Newton seeds: its fixed
    points are its equilibria."""
    ref = ReferenceMap(
        system=system,
        dt=setup.dt,
        substeps=setup.substeps,
        reach=max(reach_of(record), REACH_FLOOR),
        training_series=record,
    )
    return read_point(setup, ref, even_rows(record, setup.n_starts), [])


def point_row(out, x):
    """One measured point: the rank-1 / rank-2 reading (for a fixed point, its name), the counts, the reach, the fixed points (class,
    stability, the moduli of the three leading multipliers and the leading one itself). Returns the row, the maxima of the section
    channel on the rank-1 attractor and its tail."""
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
