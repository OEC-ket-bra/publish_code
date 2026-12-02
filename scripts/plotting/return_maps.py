"""The first-return maps of the Rossler figures, from a sections run: the local minima of y at one grid point, in order (raw/
sections.npz holds -y at them; its kind from sections.csv), and the maps from one minimum to the next of several models laid
over one another in a square panel. Nothing is computed but the sign and the pairs of consecutive values."""

from __future__ import annotations

import numpy as np

from plotting.files import read_csv

TICKS = 3  # at most this many intervals between the ticks of a return map (the same on both axes)
# the edge of a map's mark in the legend, by its marker: a filled dot has none, a cross is drawn by its edge
LEGEND_EDGES = {"o": 0, "x": 1.0}


def sequence(base, a, c):
    """The local minima of y of the sections run outputs/``base`` at the grid point (a, c), in order, and the kind its table gives
    them: (minima, kind); the minima are None when the run has no orbit there. The run keeps -y at the minima: its sign is
    turned back, so that the figure shows y itself."""
    rows = read_csv(base / "metrics" / "sections.csv")
    r = min(rows, key=lambda q: abs(q["a"] - a) + abs(q["c"] - c))
    if abs(r["a"] - a) > 1e-6 or abs(r["c"] - c) > 1e-6:
        raise SystemExit(f"({a:g}, {c:g}) is not a grid point of {base.name}")
    z = np.load(base / "raw" / "sections.npz")
    key = f"y_{int(r['index']):05d}"
    return (-np.asarray(z[key], float) if key in z.files else None), r.get("kind")


def draw(ax, series):
    """The return maps of ``series`` [(s, (colour, marker), label)] laid over one another, in that order, with the diagonal: a
    square panel with the same range and the same ticks on both axes (whole numbers where the range allows: short labels), the
    range taking every map in. Each map has its own colour and marker (told apart without the colour too). Returns the legend's
    entries, [(handle, label)] (a mark larger than the maps' own)."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    drawn = [(np.asarray(s, float), col, lab) for s, col, lab in series if s is not None and len(s) > 1]
    lo = min(s.min() for s, _, _ in drawn)
    hi = max(s.max() for s, _, _ in drawn)
    for s, (col, marker), _ in drawn:
        if marker == "o":  # a filled dot
            ax.scatter(s[:-1], s[1:], s=2.0, color=col, marker="o", linewidths=0, alpha=0.7, rasterized=True)
        elif marker == "x":  # a thin cross
            ax.scatter(s[:-1], s[1:], s=6.0, color=col, marker="x", linewidths=0.4, alpha=0.8, rasterized=True)
        else:
            raise ValueError(f"unknown marker {marker!r}")
    ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.5)
    pad = 0.04 * (hi - lo)
    locator = MaxNLocator(nbins=TICKS, steps=[1, 2, 5, 10], integer=hi - lo > 2 * TICKS)
    ticks = [t for t in locator.tick_values(lo, hi) if lo - pad <= t <= hi + pad]
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal")
    return [
        (Line2D([], [], ls="", marker=marker, ms=5, mew=LEGEND_EDGES[marker], color=col), lab)
        for _, (col, marker), lab in drawn
    ]
