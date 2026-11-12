"""Fig. 2, the mixture's own fixed points followed along c by continuation, column by column (:func:`track_column`): its Hopf
curve and its fold, each solved by Newton on its augmented system, and its Zero-Hopf point (:func:`zero_hopf_point`). The census
of a plane run names fixed points by the target's equilibria and so records nothing below the target's fold.
"""

from __future__ import annotations

import numpy as np

from rcbif import analysis
from rcbif.run_reservoir import listen_seed, state_saturation


def describe_fixed_point(tri, a, c, state, multipliers):
    """The columns of a fixed point of the mixture at (a, c) in the tables of its branches: the readout, the modulus and argument
    of the leading complex pair and the leading real multiplier (of the four leading multipliers), the rails fraction."""
    r = tri.loop(a, c).readout(state)
    mu = analysis.leading_multipliers(multipliers, 4)
    pair = mu[np.abs(mu.imag) > 1e-9]
    real = mu[np.abs(mu.imag) <= 1e-9].real
    return {
        "a": float(a),
        "c": float(c),
        "x": float(r[0]),
        "y": float(r[1]),
        "z": float(r[2]),
        "pair_mod": float(np.abs(pair[0])) if pair.size else None,
        "pair_arg": float(abs(np.angle(pair[0]))) if pair.size else None,
        "real": float(real[np.argmax(np.abs(real))]) if real.size else None,
        "rails": state_saturation(state),
    }


def track_column(tri, a, c_window, steps):
    """The mixture's own fixed points along the column a: the branch through the fixed point that stands for the target's P2 at the
    top of ``c_window``, followed downwards in c by :func:`rcbif.analysis.continue_branch` (``steps``: its ``first_step``,
    ``largest_step`` and ``smallest_step``). The branch turns at the mixture's fold and comes back up in c as the fixed point that
    stands for P1; it ends where it leaves the window or the records' box (the bounding box of the three training series, widened by
    a tenth of the reach on each side: the data say nothing about a fixed point beyond it). Between two consecutive points of it,

    * a change of sign of the heading is a fold, solved by :func:`rcbif.analysis.bifurcation_point` from the point nearer to it;
    * a crossing of 1 by the modulus of the leading complex pair is a Hopf point, solved by the same from the linear interpolation
      of the two points.

    Returns

    * the rows of the branch, one per point: its side (P2 before the fold, P1 after), the columns of
      :func:`describe_fixed_point`, stability, the heading (the component along c of the branch's unit tangent);
    * the bifurcation points, one row each: kind (fold / Hopf), side, the same columns there (at a fold the real multiplier is 1,
      at a Hopf point the pair's modulus), the c Newton started from, whether it converged, its residual, and the state;
    * the column's summary: the Hopf points of each side and the fold (those Newton converged on), the modulus of the complex pair
      on the fold, the number of points, the lowest c and why the branch ended.
    """
    setup = tri.setup
    eye = np.eye(tri.res.n)
    lo, hi = tri.T.min(axis=0) - 0.1 * tri.reach, tri.T.max(axis=0) + 0.1 * tri.reach
    column = {
        "a": float(a),
        "hopf": [],
        "hopf_P1": [],
        "fold": None,
        "pair_mod_at_fold": None,
        "n_points": 0,
        "lowest_c": None,
        "ended": None,
    }

    def family(state, c):
        return tri.loop(a, c).tangent(state, eye)

    def outside_records(state, c):
        r = tri.loop(a, c).readout(state)
        return None if np.all((r >= lo) & (r <= hi)) else "left the records' box"

    def bifurcation(kind, side, state, c_start):
        solved = analysis.bifurcation_point(family, state, [c_start], [kind])
        c = float(solved["parameters"][0])
        return {
            "kind": kind,
            "side": side,
            **describe_fixed_point(tri, a, c, solved["state"], np.linalg.eigvals(family(solved["state"], c)[1])),
            "c_start": float(c_start),
            "converged": bool(solved["converged"]),
            "residual": float(solved["residual"]),
            "state": solved["state"],
        }

    c_top = float(c_window[1])
    equilibria = setup.system(a, c_top).equilibria()
    if "inner" not in equilibria:
        return [], [], {**column, "ended": "the target has no equilibrium at the top of the window"}
    start, converged, _ = analysis.fixed_point(
        tri.loop(a, c_top), listen_seed(tri.res, equilibria["inner"], setup.warm)
    )
    if not converged:
        return [], [], {**column, "ended": "no fixed point at the top of the window"}
    points, ended = analysis.continue_branch(family, start, c_top, -1.0, c_window, stop=outside_records, **steps)

    rows, bifurcations, side = [], [], "P2"
    for k, point in enumerate(points):
        here = describe_fixed_point(tri, a, point["parameter"], point["state"], point["multipliers"])
        if k > 0:
            before, side_before = points[k - 1], side
            if before["heading"] * point["heading"] < 0:
                nearer = min((before, point), key=lambda q: abs(q["heading"]))
                bifurcations.append(bifurcation("fold", "", nearer["state"], nearer["parameter"]))
                side = {"P2": "P1", "P1": "P2"}[side]  # past the fold the branch stands for the other equilibrium
            m0, m1 = rows[-1]["pair_mod"], here["pair_mod"]
            if m0 is not None and m1 is not None and (m0 - 1.0) * (m1 - 1.0) < 0:
                w = (1.0 - m0) / (m1 - m0)
                bifurcations.append(
                    bifurcation(
                        "hopf",
                        side_before if w < 0.5 else side,
                        before["state"] + w * (point["state"] - before["state"]),
                        before["parameter"] + w * (point["parameter"] - before["parameter"]),
                    )
                )
        stable = bool(np.abs(point["multipliers"]).max() < 1.0)
        rows.append({"side": side, **here, "stable": stable, "heading": point["heading"]})

    solved = [b for b in bifurcations if b["converged"]]
    folds = [b for b in solved if b["kind"] == "fold"]
    column.update(
        hopf=[b["c"] for b in solved if b["kind"] == "hopf" and b["side"] == "P2"],
        hopf_P1=[b["c"] for b in solved if b["kind"] == "hopf" and b["side"] == "P1"],
        fold=folds[0]["c"] if folds else None,
        pair_mod_at_fold=folds[0]["pair_mod"] if folds else None,
        n_points=len(rows),
        lowest_c=min((r["c"] for r in rows), default=None),
        ended=ended,
    )
    return rows, bifurcations, column


def zero_hopf_point(tri, bifurcations):
    """The mixture's own Zero-Hopf point: on its fold, where the complex pair lies on the unit circle. It is bracketed by the
    folds (rows of :func:`track_column`) of two neighbouring columns whose complex pair's moduli lie on either side of 1, and solved
    by :func:`rcbif.analysis.bifurcation_point` in (a, c) with both conditions, from the linear interpolation of the two folds.
    Returns the row of the point (the columns of :func:`describe_fixed_point`, the (a, c) Newton started from, whether it converged,
    its residual); None when no two neighbouring folds bracket it."""
    eye = np.eye(tri.res.n)

    def family(state, a, c):
        return tri.loop(a, c).tangent(state, eye)

    folds = sorted(
        (b for b in bifurcations if b["kind"] == "fold" and b["converged"] and b["pair_mod"] is not None),
        key=lambda b: b["a"],
    )
    for f0, f1 in zip(folds[:-1], folds[1:]):
        if (f0["pair_mod"] - 1.0) * (f1["pair_mod"] - 1.0) < 0:
            w = (1.0 - f0["pair_mod"]) / (f1["pair_mod"] - f0["pair_mod"])
            a_start, c_start = f0["a"] + w * (f1["a"] - f0["a"]), f0["c"] + w * (f1["c"] - f0["c"])
            solved = analysis.bifurcation_point(
                family, f0["state"] + w * (f1["state"] - f0["state"]), [a_start, c_start], ["fold", "hopf"]
            )
            a, c = (float(v) for v in solved["parameters"])
            return {
                **describe_fixed_point(tri, a, c, solved["state"], np.linalg.eigvals(family(solved["state"], a, c)[1])),
                "a_start": float(a_start),
                "c_start": float(c_start),
                "converged": bool(solved["converged"]),
                "residual": float(solved["residual"]),
            }
    return None
