"""The Lorenz route, what the runs of both groups share: the box a model is held to (:func:`model_box`), the configuration of
one seed of a seed study (:func:`seed_config`) and the printout of a sweep's events (:func:`print_events`).
"""

from __future__ import annotations

from collections import Counter

from rcbif.io import OUTPUTS
from rcbif.lorenz_route.events import GRID_TOL
from rcbif.target_box import box_of_table


def model_box(cfg, n_axes, margin):
    """The box a model of ``cfg`` is held to (:mod:`rcbif.target_box`): the extent of the first ``n_axes`` coordinates of the
    target over a range of rho, read from the target's run (``box_from``: its points.csv), each side widened by ``margin``
    times its length. The range is the line's grid; for the gain, whose variable the target does not have, the line's
    range (``box_rho``)."""
    if cfg["method"] == "line":
        lo, hi = float(cfg["grid"]["lo"]), float(cfg["grid"]["hi"])
    elif cfg["method"] == "gain":
        lo, hi = float(cfg["box_rho"]["lo"]), float(cfg["box_rho"]["hi"])
    else:
        raise ValueError(f"no box for method {cfg['method']!r}")
    return box_of_table(
        OUTPUTS / cfg["box_from"] / "metrics" / "points.csv",
        lambda r: lo - GRID_TOL <= float(r["x"]) <= hi + GRID_TOL,
        n_axes,
        margin,
    )


def seed_config(cfg, kind, study, seed, method):
    """The configuration of one method of one seed of a seed study ``cfg``: the study's configuration without its lists of
    methods and seeds, with the entries of the method (``cfg["methods"][method]``), the ``kind`` that runs it, its own
    experiment (``<study>/s<kk>/<method>``: where it is laid out) and the reservoir's ``seed``."""
    c = {k: v for k, v in cfg.items() if k not in ("methods", "seeds")}
    c.update(cfg["methods"][method], kind=kind, experiment=f"{study}/s{seed:02d}/{method}")
    c["rc"] = dict(cfg["rc"], reservoir=dict(cfg["rc"]["reservoir"], seed=int(seed)))
    return c


def print_events(rows, ev, extra=""):
    """Print what a sweep found: how many grid points have each rank-1 label, where the origin is stable and how it loses
    stability, and the events (``ev``, :func:`rcbif.lorenz_route.events.full_events`); ``extra`` is printed before the
    seconds."""
    print("labels: " + ", ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in rows).most_common()), flush=True)
    losses = [
        f"{d['between']} {d['kind']} ({d['multiplier']}, continued {d['continued']}, near: "
        + ", ".join(
            f"{q['class']} {'stable' if q['stable'] else 'unstable'} side {q['side']} at {q['distance']}"
            for q in d["near"]
        )
        + ")"
        for d in ev["origin_losses"]
    ]
    print(f"origin stable on {ev['origin_stable']}; loses stability: " + "; ".join(losses), flush=True)
    print(
        f"events: origin unstable {ev['origin_unstable']}, pitchfork {ev['pitchfork']}, C+- from {ev['mirror_pair_from']},"
        f" homoclinic {ev['homoclinic']}, the branches chaotic from {ev['branch_chaos_+']} (+) {ev['branch_chaos_-']} (-),"
        f" Hopf {ev['hopf']}, chaos from {ev['chaos_from']}, leaves from {ev['leaves_from']}"
        + extra
        + f"; {ev['seconds']} s",
        flush=True,
    )
