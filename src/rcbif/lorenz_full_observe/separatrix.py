"""Fig. 1, Sparrow's separatrix method: the two branches of the origin's unstable manifold followed at a point, a rollout apart
from the classification (:func:`separatrix_branches`).
"""

from __future__ import annotations

import numpy as np

from rcbif import multistart
from rcbif.classify import section


def separatrix_branches(model, fps: list[dict], attractors: list[dict], channel: int, cfg: dict) -> list[dict]:
    """Sparrow's separatrix method on the origin's unstable manifold (Sparrow 1982, p. 32).

    The two orbits that leave the origin along its leading unstable direction, at ``+-delta`` (branch '+' is the one that
    leaves towards larger x, '-' the other), are followed for ``horizon_time_units`` and read at the maxima of the section
    channel (z): on which side of the origin each maximum lies, 'R' (x above the origin's) or 'L'. Below the homoclinic
    explosion a branch stays on its own side (the '+' branch reads RRRR...); above it the branch goes over to the other side
    at its first return (RLLL...). ``switches`` counts the changes of side along the whole orbit, ``sides`` keeps the first
    12 maxima.

    The first return is decided by the second turn of the branch, a few time units after it leaves the origin. The branch is
    followed for the whole horizon all the same: just after the pitchfork it takes more than a hundred time units to leave, and
    a rule that stops at the second maximum would have to tell a turn from the rounding ripple of a branch at rest on C+- (which
    gives thousands of maxima, all on the side it rests on: they change no side here).

    The method applies only where the model's own mirror pair C+- is there and both of it stable, and none of the point's
    attractors is chaotic: elsewhere a branch has nowhere to come to rest and its sides say nothing about the explosion, and
    the two rows say ``applies`` False and nothing more.

    ``fps`` and ``attractors`` are the census and the attractors of the point (:func:`rcbif.multistart.measure_point`),
    ``cfg`` the classifier's ``separatrix`` entry. Nothing here feeds the classification: it is a separate rollout. Returns
    one row per branch, or none when the origin is absent or still stable.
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
    if not stable_pair or chaos:  # outside the method's domain
        return [{"branch": branch, "applies": False} for branch in "+-"]
    delta = float(cfg["delta"])
    steps = int(round(float(cfg["horizon_time_units"]) / model.dt))
    # the two starts: the origin moved by delta along its unstable direction, one way and the other. The sign of the direction
    # (an eigenvector) is arbitrary, so it is turned to point towards larger x: the first start is the branch '+'
    towards_plus = dirs[0] if model.readout(dirs[0][None, :])[0, 0] > 0 else -dirs[0]
    starts = np.stack([origin["state"] + delta * towards_plus, origin["state"] - delta * towards_plus])
    obs = np.asarray(model.rollout(starts, steps)["observations"])
    x_origin = float(origin["readout"][0])
    rows = []
    for j, (branch, own_side) in enumerate((("+", 1.0), ("-", -1.0))):
        orbit = obs[:, j, :]
        finite = np.all(np.isfinite(orbit), axis=1)
        n = orbit.shape[0] if finite.all() else int(np.argmin(finite))  # the samples before the orbit diverges
        _, points = section(orbit[:n], channel)
        sides = np.sign(points[:, 0] - x_origin) if points.size else np.zeros(0)
        rows.append(
            {
                "branch": branch,
                "applies": True,
                "delta": delta,
                "horizon": float(n * model.dt),
                "diverged": bool(n < steps),
                "sides": "".join("R" if s > 0 else "L" for s in sides[:12]),
                # the changes of side, counted from the branch's own side
                "switches": int(np.count_nonzero(np.diff(np.concatenate([[own_side], sides])) != 0)),
            }
        )
    return rows
