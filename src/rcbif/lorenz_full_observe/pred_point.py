"""Fig. 1, one prediction point: a model at one value of the sweep variable, read by the one procedure
(:func:`rcbif.multistart.measure_point`, the settings of classifier.json).

* the line (:func:`measure_line`): the models of two training points rho_A, rho_B mixed as (1 - s) Phi_A + s Phi_B
  (:class:`rcbif.closed_loop.CloopMix`), read at rho(s) = rho_A + s (rho_B - rho_A);
* the gain (:func:`measure_gain`): the model of one training point with its feedback scaled, s -> tanh((A + eps W_in W_out) s + b)
  (:class:`rcbif.closed_loop.CloopEps`);
* the target (:func:`measure_truth`): the same procedure on its time-dt map (:class:`rcbif.reference_map.ReferenceMap`) from
  states of its records;
* the fixed points are named by :func:`namer` (the geometric names, with one origin), for the model and the target alike;
* every reading carries the two branches of the origin's unstable manifold (:mod:`rcbif.lorenz_full_observe.separatrix`).
"""

from __future__ import annotations

import numpy as np

from rcbif import analysis, multistart
from rcbif.classify import Thresholds, fixed_point_class
from rcbif.closed_loop import CloopMix
from rcbif.lorenz_full_observe.separatrix import separatrix_branches
from rcbif.lorenz_full_observe.setup import Setup
from rcbif.lorenz_full_observe.train_point import records
from rcbif.reference_map import ReferenceMap
from rcbif.run_reservoir import even_rows, listen_seed, reach_of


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
    """The model of one training point at its feedback gain (``loop.eps``), from ``n_starts`` of its training states. Newton starts from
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
