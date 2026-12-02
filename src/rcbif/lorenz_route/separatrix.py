"""The Lorenz route, Sparrow's separatrix method: the two branches of the origin's unstable manifold followed at a point, a
rollout apart from the classification (:func:`separatrix_branches`). The branches are followed in the model's own state space,
so the method is the same whatever the model reads out.
"""

from __future__ import annotations

import numpy as np

from rcbif import analysis, multistart
from rcbif.classify import Thresholds, Windows, section
from rcbif.target_box import DataBounds, data_centre

# the first maxima of a branch whose sides are written (``sides``): enough to see its first return and a few turns after it
SIDES_KEPT = 12


def separatrix_branches(
    model, fps: list[dict], channel: int, cfg: dict, windows: Windows, th: Thresholds, bounds=None
) -> list[dict]:
    """Sparrow's separatrix method on the origin's unstable manifold (Sparrow 1982, p. 32).

    The two orbits that leave the origin along its leading unstable direction, at ``+-delta`` (branch '+' is the one that
    leaves towards larger x, '-' the other), are followed for ``horizon_time_units`` and read at the maxima of the section
    channel (z; x for a readout of x alone): on which side of the origin each maximum lies, 'R' (x above the origin's) or 'L'.
    A row's ``horizon`` is the time the branch was followed: the whole horizon, or up to where it diverged.

    * The homoclinic explosion. Below it a branch stays on its own side (the '+' branch reads RRRR...); above it the branch
      goes over to the other side at its first return (RLLL...). ``switches`` counts the changes of side along the whole
      orbit, ``sides`` keeps the first :data:`SIDES_KEPT` maxima.
    * The chaotic attractor. Below its onset a branch comes to rest on one of C+-; from it on the branch wanders. A branch
      is ``chaotic`` when, at the end of the horizon, it is not at rest (its last window, the tail a sweep reads, is wider
      than ``point_fraction`` of the reach), still changes side in that window (``late_switches``), and its largest Lyapunov
      exponent from there (``lambda1``, over ``le_steps``) is above the classifier's gate ``chaos_high``.

    The first return is decided by the second turn of the branch, a few time units after it leaves the origin. The branch is
    followed for the whole horizon all the same: just after the pitchfork it takes more than a hundred time units to leave, and
    a rule that stops at the second maximum would have to tell a turn from the rounding ripple of a branch at rest on C+- (which
    gives thousands of maxima, all on the side it rests on: they change no side here).

    The method applies only where the model's own mirror pair C+- is there and both of it stable: elsewhere a branch has
    nowhere to come to rest, and the two rows say ``applies`` False and nothing more.

    A branch is read only while it stays with the target. From its first sample outside the bounds of the point (``bounds``,
    :class:`rcbif.target_box.Box` for a model of the target; :class:`rcbif.target_box.DataBounds` -- ``runaway`` times
    the reach from the data's centre -- when None) it has ``diverged``: its changes of side are counted up to there, it is
    never ``chaotic``, and the events of a sweep read nothing off it. (A model can throw the branch far out and take it back;
    what it does out there is not the target's route.)

    ``fps`` is the census of the point (:func:`rcbif.multistart.measure_point`), ``cfg`` the classifier's ``separatrix``
    entry, ``windows`` and ``th`` the windows and thresholds of the classifier. Nothing here feeds the classification: it is
    a separate rollout. Returns one row per branch, or none when the origin is absent or still stable. When ``cfg`` has
    ``keep_orbits`` true (the run that draws the branches), a row where the method applies also holds ``orbit``: the branch
    in the readout, up to where it diverges.
    """
    origin = next((f for f in fps if f["class"] == "origin"), None)
    if origin is None:
        return []
    dirs = multistart.unstable_directions(model, origin["state"], limit=1)
    if not dirs:
        return []
    pair = [f for f in fps if f["class"] == "mirror pair"]
    if len(pair) < 2 or not all(f["stable"] for f in pair):  # outside the method's domain
        return [{"branch": branch, "applies": False} for branch in "+-"]
    delta = float(cfg["delta"])
    steps = int(round(float(cfg["horizon_time_units"]) / model.dt))
    window = windows.rollout_steps - windows.rollout_transient  # the tail a sweep reads an orbit over
    # the two starts: the origin moved by delta along its unstable direction, one way and the other. The sign of the direction
    # (an eigenvector) is arbitrary, so it is turned to point towards larger x: the first start is the branch '+'
    towards_plus = dirs[0] if model.readout(dirs[0][None, :])[0, 0] > 0 else -dirs[0]
    starts = np.stack([origin["state"] + delta * towards_plus, origin["state"] - delta * towards_plus])
    rolled = model.rollout(starts, steps)
    obs = np.asarray(rolled["observations"])
    x_origin = float(origin["readout"][0])
    if bounds is None:  # the target itself
        bounds = DataBounds(th, model.reach, data_centre(model))
    rows = []
    for j, (branch, own_side) in enumerate((("+", 1.0), ("-", -1.0))):
        orbit = obs[:, j, :]
        gone = bounds.outside(orbit)
        n = int(np.argmax(gone)) if gone.any() else orbit.shape[0]  # the samples before the branch diverges
        _, points = section(orbit[:n], channel)
        sides = np.sign(points[:, 0] - x_origin) if points.size else np.zeros(0)
        row = {
            "branch": branch,
            "applies": True,
            "delta": delta,
            "horizon": float(n * model.dt),
            "diverged": bool(n < steps),
            "sides": "".join("R" if s > 0 else "L" for s in sides[:SIDES_KEPT]),
            # the changes of side, counted from the branch's own side
            "switches": int(np.count_nonzero(np.diff(np.concatenate([[own_side], sides])) != 0)),
            "late_switches": None,
            "lambda1": None,
            "chaotic": False,
        }
        tail = orbit[-window:]
        # not at rest: a branch followed to the end whose last window is wider than point_fraction of the reach
        if not row["diverged"] and float(np.max(np.ptp(tail, axis=0))) >= th.point_fraction * model.reach:
            late = np.sign(section(tail, channel)[1][:, 0] - x_origin)
            exponents = analysis.lyapunov_spectrum(model, rolled["final_states"][j], count=3, steps=windows.le_steps)
            row["late_switches"] = int(np.count_nonzero(np.diff(late) != 0))
            row["lambda1"] = float(exponents["per_time"][0]) if exponents["valid"] else None
            row["chaotic"] = bool(
                row["late_switches"] > 0 and row["lambda1"] is not None and row["lambda1"] > th.chaos_high
            )
        if cfg.get("keep_orbits", False):
            row["orbit"] = orbit[:n]
        rows.append(row)
    return rows
