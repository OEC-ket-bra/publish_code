"""How a label looks in every figure: the colours of the orbit labels, the styles of the three Lyapunov exponents, the legend box,
and the bands that paint the rank-1 label along a sweep (a fixed point by its name)."""

from __future__ import annotations

import numpy as np

LABEL_COLOURS = {
    "chaotic": "#c0392b",
    "fixed point": "#1f4e9c",
    "diverged": "0.6",
    "saturated": "0.4",
    "unresolved": "#8e44ad",
    "torus": "#16a085",
}
PERIOD_COLOUR = "#e67e22"  # the periodic orbits, whatever their period
LE_STYLE = (
    ("#d81b60", "o", "-"),
    ("#2e7d32", "s", "--"),
    ("#6d4c41", "^", ":"),
)  # lambda_1, lambda_2, lambda_3: colour, the RC's marker, the target's line style
LEG = dict(
    frameon=True, framealpha=0.5, edgecolor="none", fancybox=False, handletextpad=0.4, columnspacing=1.0, borderpad=0.3
)

FIXED_STYLE = {
    "origin": ("#9ecae1", None),
    "mirror pair": (LABEL_COLOURS["fixed point"], None),
    "other": (LABEL_COLOURS["fixed point"], "////"),
    "z-axis": ("#0b1d40", None),
}  # a fixed point by its name: colour, hatch
FIXED_NAMES = {
    "origin": "fixed point: the origin",
    "mirror pair": "fixed point: $C_\\pm$",
    "other": "fixed point: other",
    "z-axis": "fixed point: on the $z$ axis",
}
BAND_ORDER = (
    "chaotic",
    "torus",
    "period-k",
    "mirror pair",
    "origin",
    "other",
    "z-axis",
    "fixed point",
    "unresolved",
    "diverged",
    "saturated",
)


def colour(label):
    """The colour of an orbit label: its own, the periodic orbits' for any period, black for a label without one."""
    if label in LABEL_COLOURS:
        return LABEL_COLOURS[label]
    elif str(label).startswith("period"):
        return PERIOD_COLOUR
    else:  # a label the figures have no colour for
        return "k"


def band_key(label, fixed_class=None):
    """The colour class of one grid point in a band of the rank-1 label: a fixed point by its name (when it has one), the periods
    together, the rest by their label."""
    if label == "fixed point" and fixed_class in FIXED_STYLE:
        return fixed_class
    elif str(label).startswith("period"):
        return "period-k"
    else:  # every other label is its own class
        return label


def band_style(key):
    """The colour and the hatch of a colour class of the bands."""
    if key in FIXED_STYLE:
        return FIXED_STYLE[key]
    return colour(key), None


def label_band(ax, y, xs, labels, classes=None, step=None, height=0.8):
    """One horizontal band of the rank-1 label along a sweep at height ``y``: a bar of the grid's width at every grid point, coloured
    by :func:`band_key` (``classes``: the name of the fixed point at each grid point, or None). Returns the keys drawn."""
    xs = np.asarray(xs, float)
    if step is None:
        u = np.unique(xs)
        step = float(np.min(np.diff(u))) if u.size > 1 else 1.0
    keys = set()
    for i, (x, lab) in enumerate(zip(xs, labels)):
        k = band_key(lab, None if classes is None else classes[i])
        c, h = band_style(k)
        ax.barh(
            y, step, left=x - step / 2, height=height, color=c, linewidth=0, hatch=h, edgecolor="white" if h else None
        )
        keys.add(k)
    return keys


def band_legend(ax, keys, **kw):
    """The legend of the bands: one entry per colour class drawn, in BAND_ORDER (a class outside it after them, by name)."""
    from matplotlib.patches import Patch

    handles, names = [], []
    for k in sorted(keys, key=lambda v: (BAND_ORDER.index(v) if v in BAND_ORDER else len(BAND_ORDER), v)):
        c, h = band_style(k)
        handles.append(Patch(facecolor=c, hatch=h, edgecolor="white" if h else c))
        names.append(FIXED_NAMES.get(k, k))
    return ax.legend(handles, names, **kw)
