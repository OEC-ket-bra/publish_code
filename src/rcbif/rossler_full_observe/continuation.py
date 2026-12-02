"""Fig. 2, the mixture's own fixed points followed along c by continuation, column by column (:func:`track_column`): its Hopf
curve and its fold, each solved by Newton on its augmented system, and its Zero-Hopf point (:func:`zero_hopf_point`). The census
of a plane run names fixed points by the target's equilibria and so records nothing below the target's fold.
"""

from __future__ import annotations

import numpy as np

from rcbif import analysis
from rcbif.closed_loop import state_saturation
from rcbif.run_reservoir import listen_seed

# the records' box a branch is followed in: the bounding box of the training rows of the three records, each side widened at both
# ends by this fraction of the reach, the same width for every coordinate (the classifier's ``box_margin`` instead widens the
# target's extent over the run's part of the plane by that fraction of each side's own length)
RECORDS_BOX_MARGIN = 0.1
# past a fold the branch stands for the other equilibrium
OTHER_SIDE = {"P2": "P1", "P1": "P2"}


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
    top of ``c_window`` (:func:`branch_start`), followed downwards in c by :func:`rcbif.analysis.continue_branch` (``steps``: its
    ``first_step``, ``largest_step`` and ``smallest_step``). The branch turns at the mixture's fold and comes back up in c as the
    fixed point that stands for P1; it ends where it leaves the window or the records' box (:func:`records_box_rule`: the data say
    nothing about a fixed point beyond it). Between two consecutive points of it (:func:`read_branch`),

    * a change of sign of the heading is a fold, solved by :func:`rcbif.analysis.bifurcation_point` from the point nearer to it;
    * a crossing of 1 by the modulus of the leading complex pair is a Hopf point, solved by the same from the linear interpolation
      of the two points.

    Returns

    * the rows of the branch, one per point: its side (P2 before the fold, P1 after), the columns of
      :func:`describe_fixed_point`, stability, the heading (the component along c of the branch's unit tangent);
    * the bifurcation points, one row each: kind (fold / Hopf), side, the same columns there (at a fold the real multiplier is 1,
      at a Hopf point the pair's modulus), the c Newton started from, whether it converged, its residual, and the state;
    * the column's summary (:func:`column_summary`).
    """
    family = column_family(tri, a)
    stop = records_box_rule(tri, a)
    c_top = float(c_window[1])
    start, no_start = branch_start(tri, a, c_top)
    if start is None:
        return [], [], column_summary(a, [], [], no_start)
    points, ended = analysis.continue_branch(family, start, c_top, -1.0, c_window, stop=stop, **steps)
    rows, bifurcations = read_branch(tri, a, family, points)
    return rows, bifurcations, column_summary(a, rows, bifurcations, ended)


def column_family(tri, a):
    """The mixture on the column a as the family that :func:`rcbif.analysis.continue_branch` and
    :func:`rcbif.analysis.bifurcation_point` take: family(state, c) = (F(state; c), DF(state; c))."""
    eye = np.eye(tri.res.n)

    def family(state, c):
        return tri.loop(a, c).tangent(state, eye)

    return family


def records_box_rule(tri, a):
    """The rule that ends a branch of the column a outside the records' box (``stop`` of :func:`rcbif.analysis.continue_branch`):
    None while the readout of the fixed point lies in the box, else the reason. The box is the bounding box of the training rows
    of the three records, each side widened at both ends by ``RECORDS_BOX_MARGIN`` times the reach."""
    lo, hi = tri.T.min(axis=0) - RECORDS_BOX_MARGIN * tri.reach, tri.T.max(axis=0) + RECORDS_BOX_MARGIN * tri.reach

    def outside_records(state, c):
        r = tri.loop(a, c).readout(state)
        return None if np.all((r >= lo) & (r <= hi)) else "left the records' box"

    return outside_records


def branch_start(tri, a, c_top):
    """The fixed point a branch of the column a starts from, at the top c_top of the window: Newton on the mixture from the state
    the reservoir reaches by listening to the target's P2 (its inner equilibrium) at (a, c_top). Returns the state and None, or
    None and why there is none."""
    equilibria = tri.setup.system(a, c_top).equilibria()
    if "inner" not in equilibria:
        return None, "the target has no equilibrium at the top of the window"
    start, converged, _ = analysis.fixed_point(
        tri.loop(a, c_top), listen_seed(tri.res, equilibria["inner"], tri.setup.warm)
    )
    if not converged:
        return None, "no fixed point at the top of the window"
    return start, None


def read_branch(tri, a, family, points):
    """The rows of a branch of the column a (``points`` of :func:`rcbif.analysis.continue_branch`) and its fold and Hopf points,
    in order along it. Each point gets its side (P2 from the start, the other equilibrium past each fold), the columns of
    :func:`describe_fixed_point`, whether it is stable, and its heading. Between a point and the one before, a fold
    (:func:`fold_start`) is solved first and then a Hopf point (:func:`hopf_fraction`), which takes the side of the nearer of the
    two points."""
    rows, bifurcations, side = [], [], "P2"
    for k, point in enumerate(points):
        here = describe_fixed_point(tri, a, point["parameter"], point["state"], point["multipliers"])
        if k > 0:
            before, side_before = points[k - 1], side
            nearer = fold_start(before, point)
            if nearer is not None:
                bifurcations.append(solve_bifurcation(tri, a, family, "fold", "", nearer["state"], nearer["parameter"]))
                side = OTHER_SIDE[side]
            w = hopf_fraction(rows[-1]["pair_mod"], here["pair_mod"])
            if w is not None:
                bifurcations.append(
                    solve_bifurcation(
                        tri,
                        a,
                        family,
                        "hopf",
                        side_before if w < 0.5 else side,
                        before["state"] + w * (point["state"] - before["state"]),
                        before["parameter"] + w * (point["parameter"] - before["parameter"]),
                    )
                )
        stable = bool(np.abs(point["multipliers"]).max() < 1.0)
        rows.append({"side": side, **here, "stable": stable, "heading": point["heading"]})
    return rows, bifurcations


def fold_start(before, point):
    """Where a fold between two consecutive points of a branch is solved from: if the heading changes sign between them (the
    branch turns back in c), the one whose heading is nearer zero; else None."""
    if before["heading"] * point["heading"] < 0:
        return min((before, point), key=lambda q: abs(q["heading"]))
    return None


def hopf_fraction(m0, m1):
    """Where the modulus of the complex pair crosses 1 between two consecutive points of a branch (``m0``, ``m1``: its moduli
    there, None without a pair), as the fraction of the way from the first to the second (linear interpolation); None where it
    does not cross."""
    if m0 is not None and m1 is not None and (m0 - 1.0) * (m1 - 1.0) < 0:
        return (1.0 - m0) / (m1 - m0)
    return None


def solve_bifurcation(tri, a, family, kind, side, state, c_start):
    """The fold or Hopf point (``kind``) of the column a near (``state``, ``c_start``), solved by
    :func:`rcbif.analysis.bifurcation_point`: its row (kind, side, the columns of :func:`describe_fixed_point` there, the c Newton
    started from, whether it converged, its residual, and the state, which the Zero-Hopf point starts from)."""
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


def column_summary(a, rows, bifurcations, ended):
    """The summary of the column a in events.json: the Hopf points of each side and the fold (those Newton converged on), the
    modulus of the complex pair on the fold, the number of points, the lowest c and why the branch ended (``ended``)."""
    solved = [b for b in bifurcations if b["converged"]]
    folds = [b for b in solved if b["kind"] == "fold"]
    return {
        "a": float(a),
        "hopf": [b["c"] for b in solved if b["kind"] == "hopf" and b["side"] == "P2"],
        "hopf_P1": [b["c"] for b in solved if b["kind"] == "hopf" and b["side"] == "P1"],
        "fold": folds[0]["c"] if folds else None,
        "pair_mod_at_fold": folds[0]["pair_mod"] if folds else None,
        "n_points": len(rows),
        "lowest_c": min((r["c"] for r in rows), default=None),
        "ended": ended,
    }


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
