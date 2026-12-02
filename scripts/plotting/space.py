"""The panels in (x, y, z) of the Lorenz figures: the records the models are trained on, an orbit of a model with its fixed points,
the two branches of the origin's unstable manifold -- set in one box when they stand side by side, so that they share their scale.
A fixed point is black, filled when it is stable and hollow when it is not, its mark by its kind (:data:`MARKERS`: the origin a
diamond, C+- and the Rossler system's fixed points a dot), as in the bifurcation diagrams. Nothing is computed here: the orbits
come from records.csv and raw/, the fixed points from fixed_points.csv or the target's formula.
"""

from __future__ import annotations

import numpy as np

from plotting import paper

TICKS = 3  # at most this many intervals between the ticks of an axis in (x, y, z)
FIXED_LEGEND_SIZE = 9.0  # points: the fixed points' legend, each entry on one line in a panel of a row of four
TICK_PAD, LABEL_PAD = -3, -6  # the tick labels and the axes' names drawn close to the box, at the paper's sizes
# the colour of a record, by its start (a record alone: the first)
STARTS = ("#1b9e77", "#d95f02", "#7570b3", "#e7298a")
LORENZ_VIEW = (22.0, -58.0)  # the elevation and the azimuth every panel of the Lorenz system in (x, y, z) is seen from
BRANCHES = {"+": "#c0392b", "-": "#1f4e9c"}  # the branch that leaves the origin towards larger x, and the other
BRANCH_NAMES = {"+": "+", "-": "−"}  # a branch as the figures name it (a minus sign, not a hyphen)


# a fixed point's kind: its mark, and its name in a legend. The origin and C+- are told apart by the mark, not by the colour alone
MARKERS = {"C+-": "o", "fixed point": "o", "origin": "D"}
KIND_NAMES = {"C+-": "$C_\\pm$", "fixed point": "fixed point", "origin": "origin"}


def marker_of(kind):
    """The mark of a fixed point of ``kind`` (:data:`MARKERS`): the origin, C+-, or a fixed point of the Rossler system."""
    if kind not in MARKERS:
        raise ValueError(f"unknown kind of fixed point {kind!r}")
    return MARKERS[kind]


def fixed_point(ax, r, stable, kind, ms=3.2):
    """A fixed point of ``kind`` at its readout ``r``: black, filled when it is stable, hollow when it is not, its mark by its kind
    (:func:`marker_of`). Returns (kind, whether it is stable), for the legend (:func:`fixed_point_legend`)."""
    ax.plot(
        [r[0]], [r[1]], [r[2]], marker_of(kind), color="k", mfc="k" if stable else "white", ms=ms, mew=0.7, zorder=5
    )
    return kind, bool(stable)


def fixed_point_handles(present):
    """The legend's handles of the fixed points' marks: one for each (kind, stable) ``present`` (one not drawn has none), C+- or
    the Rossler system's fixed points first, then the origin; stable before unstable; each named by its label."""
    from matplotlib.lines import Line2D

    drawn = set(present)
    return [
        Line2D(
            [],
            [],
            ls="",
            marker=marker_of(kind),
            color="k",
            mfc="k" if stable else "white",
            ms=4,
            mew=0.8,
            label=f"{'stable' if stable else 'unstable'} {KIND_NAMES[kind]}",
        )
        for kind in ("C+-", "fixed point", "origin")
        for stable in (True, False)
        if (kind, stable) in drawn
    ]


def fixed_point_legend(ax, present, **kw):
    """The legend of the fixed points' marks, for a row of panels (put on its first one): an entry for each (kind, stable)
    ``present`` on the row (:func:`fixed_point_handles`). Its text smaller than the other legends', each entry on one line inside
    a narrow panel (FIXED_LEGEND_SIZE)."""
    from plotting.style import LEG

    handles = fixed_point_handles(present)
    if handles:
        # narrow: clear of the panel's z axis
        where = {
            "loc": "upper left",
            "bbox_to_anchor": (-0.08, 0.97),
            "fontsize": FIXED_LEGEND_SIZE,
            "handlelength": 1.0,
            "handletextpad": 0.3,
        }
        ax.legend(handles=handles, **{**where, **LEG, **kw})


def target_equilibria(ax, rho, beta, sigma=10.0):
    """The target's equilibria at rho: the origin (stable below rho = 1) and C+- = (+-c, +-c, rho - 1), c = sqrt(beta (rho - 1)),
    stable below their Hopf point sigma (sigma + beta + 3) / (sigma - beta - 1) (24.74 at sigma = 10, beta = 8/3). Returns
    (kind, whether it is stable) of each."""
    drawn = [fixed_point(ax, (0.0, 0.0, 0.0), rho < 1.0, "origin")]
    if rho > 1.0:
        c = np.sqrt(beta * (rho - 1.0))
        stable = rho < sigma * (sigma + beta + 3.0) / (sigma - beta - 1.0)
        for s in (1.0, -1.0):
            drawn.append(fixed_point(ax, (s * c, s * c, rho - 1.0), stable, "C+-"))
    return drawn


def record_of(rows):
    """One record from its rows of records.csv: (its orbit in the order of the steps, the number of warm-up rows)."""
    q = sorted(rows, key=lambda r: r["step"])
    return np.array([[r["x"], r["y"], r["z"]] for r in q]), int(sum(bool(r["warm"]) for r in q))


def records_at(rows, rho):
    """The records at the training point ``rho`` (rows of records.csv): [(orbit, number of warm-up rows)], one per start. A
    table without a ``start`` column holds one record per training point (the loop that reads out x alone is trained on one)."""
    at = [r for r in rows if r["rho"] == rho]
    if not at:
        raise ValueError(f"no record at rho = {rho:g}")
    if "start" in at[0]:  # several starts at each training point
        return [record_of([r for r in at if r["start"] == k]) for k in sorted({r["start"] for r in at})]
    else:  # one start: the table has no start column
        return [record_of(at)]


def draw_records(ax, records, rho, beta):
    """The records at one training point, each in the colour of its start (a dot; the same four colours at every training
    point): the warm-up rows, which only wash the reservoir out, dotted; the rows the readout is fitted on solid. The target's
    equilibria at that rho; returns (kind, whether it is stable) of each."""
    for k, (U, n_warm) in enumerate(records):
        col = STARTS[k % len(STARTS)]
        ax.plot(U[: n_warm + 1, 0], U[: n_warm + 1, 1], U[: n_warm + 1, 2], lw=0.6, color=col, ls=":")
        ax.plot(U[n_warm:, 0], U[n_warm:, 1], U[n_warm:, 2], lw=0.7, color=col)
        ax.plot([U[0, 0]], [U[0, 1]], [U[0, 2]], "o", color=col, ms=2.2, mew=0)
    return target_equilibria(ax, rho, beta)


def draw_orbit(ax, U, colour, lw=0.25):
    """An orbit of a model in its readout."""
    ax.plot(U[:, 0], U[:, 1], U[:, 2], lw=lw, color=colour, alpha=0.9)


# the branches told apart by the line as well as the colour (for every reader's eyes)
BRANCH_LINES = {"+": "-", "-": "--"}


def draw_branches(ax, branches):
    """The two branches of the origin's unstable manifold, {'+': orbit, '-': orbit}, each in its colour and line."""
    for b, U in branches.items():
        if b not in BRANCH_LINES:
            raise ValueError(f"unknown branch {b!r}")
        ax.plot(
            U[:, 0], U[:, 1], U[:, 2], BRANCH_LINES[b], lw=0.7, color=BRANCHES[b], label=f"branch {BRANCH_NAMES[b]}"
        )


def box_of(orbits, pad=0.04):
    """One box around every orbit: ((x0, x1), (y0, y1), (z0, z1)), widened by ``pad`` of its size on every side."""
    U = np.vstack([np.asarray(u, float).reshape(-1, 3) for u in orbits])
    lo, hi = U.min(axis=0), U.max(axis=0)
    w = pad * (hi - lo)
    return tuple((float(a), float(b)) for a, b in zip(lo - w, hi + w))


def set_box(ax, box, elev, azim, zoom=1.2, zlabel=True, to_scale=True):
    """The panel's box (:func:`box_of`), drawn to scale (one unit is as long on every axis; with ``to_scale`` False a cube, each
    axis stretched to the same length) and ``zoom`` times the default size in its cell, seen from (``elev``, ``azim``); the axes
    named (z only when ``zlabel``: in a row of panels its name falls on the next panel, so only the last one carries it), a few
    ticks on each, so that their labels do not run into one another, the panes and the background left clear, so that a
    neighbour's labels are not covered."""
    from matplotlib.ticker import MaxNLocator

    ax.set_xlim(*box[0])
    ax.set_ylim(*box[1])
    ax.set_zlim(*box[2])
    ax.set_box_aspect([b - a for a, b in box] if to_scale else [1.0, 1.0, 1.0], zoom=zoom)
    ax.set_facecolor((1.0, 1.0, 1.0, 0.0))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("$x$", labelpad=LABEL_PAD)
    ax.set_ylabel("$y$", labelpad=LABEL_PAD)
    ax.set_zlabel("$z$" if zlabel else "", labelpad=LABEL_PAD)
    ax.tick_params(pad=TICK_PAD, labelsize=paper.SMALL)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=TICKS))
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        # the grid's lines thinner: matplotlib has no public setting for a 3D axis's grid, so its private _axinfo is set
        # (matplotlib is pinned in requirements.lock)
        axis._axinfo["grid"]["linewidth"] = 0.3
