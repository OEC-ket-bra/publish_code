"""Where a legend goes: inside its panel, the place it covers the fewest of the panel's data points (:func:`emptiest`; matplotlib's
own choice, "best", tries only the corners and the edges' middles, and a sweep's empty stretches lie elsewhere); or under all
the panels, clear of their labels (:func:`below`)."""

from __future__ import annotations

import numpy as np

STEP = 0.01  # the candidate places, this far apart in the panel's fractions
PAD = 0.01  # a point this close to the legend counts as covered
BINS = 200  # the points are counted on a grid of BINS x BINS cells over the panel


def data_points(ax):
    """The points drawn in data coordinates on ``ax``: the scatters' and the marked or plotted lines' vertices (not the vertical
    and horizontal marks, which span the panel in its own fractions)."""
    pts = [  # a scatter's points are its offsets, placed in data coordinates
        np.asarray(c.get_offsets(), float).reshape(-1, 2)
        for c in ax.collections
        if c.get_offset_transform() == ax.transData
    ]
    pts += [np.asarray(ln.get_xydata(), float).reshape(-1, 2) for ln in ax.lines if ln.get_transform() == ax.transData]
    return np.vstack(pts) if pts else np.zeros((0, 2))


def emptiest(ax, legend, xy, avoid=(), prefer="middle"):
    """Move ``legend`` of ``ax`` to the place inside the panel where it covers the fewest points of ``xy`` (an (n, 2) array in data
    coordinates; nan rows ignored) and none of the boxes ``avoid`` ((x0, y0, x1, y1) in the panel's fractions: its letter); of
    the places that cover as few, by ``prefer``: 'middle', the leftmost, then the one nearest the middle in height; 'top', the
    highest, then the leftmost."""
    fig = ax.get_figure()
    fig.canvas.draw()  # the legend's size
    box = legend.get_window_extent().transformed(ax.transAxes.inverted())
    w, h = box.width, box.height
    xy = np.asarray(xy, float).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(axis=1)]
    pts = ax.transAxes.inverted().transform(ax.transData.transform(xy)) if xy.size else np.zeros((0, 2))
    # the points counted on a fine grid of the panel, summed so that any box's count is four look-ups
    hist = np.histogram2d(pts[:, 0], pts[:, 1], bins=BINS, range=[[0.0, 1.0], [0.0, 1.0]])[0]
    total = np.zeros((BINS + 1, BINS + 1))
    total[1:, 1:] = hist.cumsum(axis=0).cumsum(axis=1)

    def covered(x0, y0):
        i0, i1 = (int(np.clip(round(v * BINS), 0, BINS)) for v in (x0 - PAD, x0 + w + PAD))
        j0, j1 = (int(np.clip(round(v * BINS), 0, BINS)) for v in (y0 - PAD, y0 + h + PAD))
        return int(total[i1, j1] - total[i0, j1] - total[i1, j0] + total[i0, j0])

    best = None
    for x0 in np.arange(0.0, 1.0 - w + 1e-9, STEP):
        for y0 in np.arange(0.0, 1.0 - h + 1e-9, STEP):
            if any(x0 < a1 and a0 < x0 + w and y0 < b1 and b0 < y0 + h for a0, b0, a1, b1 in avoid):
                continue
            if prefer == "middle":
                key = (covered(x0, y0), round(x0, 6), abs(y0 + h / 2 - 0.5))
            elif prefer == "top":
                key = (covered(x0, y0), -round(y0, 6), round(x0, 6))
            else:
                raise ValueError(f"unknown preference {prefer!r}")
            if best is None or key < best[0]:
                best = (key, x0, y0)
    if best is None:  # the legend is larger than the panel: left where it was put
        return
    legend.set_loc("lower left")
    legend.set_bbox_to_anchor((best[1], best[2]), transform=ax.transAxes)


def below(fig, handles, names, panels=None, **kw):
    """A legend of the figure under the lowest of the labels of ``panels`` (a panel in (x, y, z) reaches below its cell): centred
    on the figure when ``panels`` is None (then all its panels), else on those panels. Left out of a layout engine's reckoning,
    so that it does not push the panels apart."""
    fig.canvas.draw()  # where the panels and their labels are
    renderer = fig.canvas.get_renderer()
    axes = fig.axes if panels is None else panels
    bottom = min(ax.get_tightbbox(renderer).y0 for ax in axes)
    y = fig.transFigure.inverted().transform((0.0, bottom))[1]
    if panels is None:
        x = 0.5
    else:
        x = (min(ax.get_position().x0 for ax in axes) + max(ax.get_position().x1 for ax in axes)) / 2
    legend = fig.legend(handles, names, loc="upper center", bbox_to_anchor=(x, y), **kw)
    legend.set_in_layout(False)
    return legend
