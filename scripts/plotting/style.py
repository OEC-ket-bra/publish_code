"""How a label looks in every figure: the colours of the orbit labels, the styles of the three Lyapunov exponents, the legend box,
and the bands that paint the rank-1 label along a sweep (a fixed point by its name)."""

from __future__ import annotations

import numpy as np

LABEL_COLOURS = {
    "chaotic": "#c0392b",
    "fixed point": "#1f4e9c",
    "diverged": "0.6",
    "unresolved": "#8e44ad",
    "torus": "#16a085",
}
PERIOD_COLOUR = "#e67e22"  # the periodic orbits, whatever their period
# lambda_1, lambda_2, lambda_3: colour, the RC's marker, the target's line style
LE_STYLE = (
    ("#d81b60", "o", "-"),
    ("#2e7d32", "s", "--"),
    ("#6d4c41", "^", ":"),
)
# the ticks of the exponents' symlog axis: the powers of ten only, whose labels do not overlap
LE_TICKS = (-10, -1, 0, 1)
LEG = dict(
    frameon=True, framealpha=0.5, edgecolor="none", fancybox=False, handletextpad=0.4, columnspacing=1.0, borderpad=0.3
)
# the labels of an attractor that moves, drawn as an orbit (with the periods, period-k: :func:`is_orbit`); a fixed point and a
# diverged point are not
MOVING = ("chaotic", "torus", "unresolved")

# a fixed point by its name in the tables, as the figures draw it: one on the z axis (not the origin) is drawn as 'other'
DRAWN_AS = {"origin": "origin", "mirror pair": "mirror pair", "other": "other", "z-axis": "other"}
# a fixed point by the name it is drawn under: colour, hatch
FIXED_STYLE = {
    "origin": ("#9ecae1", None),
    "mirror pair": (LABEL_COLOURS["fixed point"], None),
    "other": (LABEL_COLOURS["fixed point"], "////"),
}
FIXED_NAMES = {
    "origin": "fixed point: the origin",
    "mirror pair": "fixed point: $C_\\pm$",
    "other": "fixed point: other",
}
# the colour classes of the bands, in the order of their legend: the attractors that move, the fixed points by their names, then
# the points without an attractor named
BAND_ORDER = (
    "chaotic",
    "torus",
    "period-k",
    "mirror pair",
    "origin",
    "other",
    "unresolved",
    "diverged",
)
BAR_HEIGHT = 0.8  # a band's bars, in the units of the rows it is drawn on (one row apart)


def is_orbit(label):
    """Whether ``label`` is that of an attractor that moves -- chaotic, a torus, a periodic orbit, unresolved (an orbit the
    classifier could not name) -- drawn as an orbit; not a fixed point (at rest) nor a diverged point (no orbit)."""
    if label in MOVING or str(label).startswith("period"):
        return True
    elif label in ("fixed point", "diverged"):
        return False
    else:
        raise ValueError(f"unknown label {label!r}")


def colour(label):
    """The colour of an orbit label: its own, the periodic orbits' for any period."""
    if label in LABEL_COLOURS:
        return LABEL_COLOURS[label]
    elif str(label).startswith("period"):
        return PERIOD_COLOUR
    else:
        raise ValueError(f"no colour for the label {label!r}")


def band_key(label, fixed_class):
    """The colour class of one grid point in a band of the rank-1 label: a fixed point by the name it is drawn under
    (:data:`DRAWN_AS`; ``fixed_class``, its name in the tables), the periods together, the other labels each its own."""
    if label == "fixed point":
        if fixed_class not in DRAWN_AS:
            raise ValueError(f"a fixed point of unknown class {fixed_class!r}")
        return DRAWN_AS[fixed_class]
    elif str(label).startswith("period"):
        return "period-k"
    elif label in ("chaotic", "torus", "unresolved", "diverged"):
        return label
    else:
        raise ValueError(f"unknown label {label!r}")


def band_style(key):
    """The colour and the hatch of a colour class of the bands: a fixed point's by its name, an attractor's by its label."""
    if key in FIXED_STYLE:
        return FIXED_STYLE[key]
    return colour(key), None


def band_name(key):
    """The name of a colour class of the bands in their legend: a fixed point's (:data:`FIXED_NAMES`), the other classes by their
    label (period-k for the periods)."""
    if key in FIXED_NAMES:
        return FIXED_NAMES[key]
    elif key in ("chaotic", "torus", "period-k", "unresolved", "diverged"):
        return key
    else:
        raise ValueError(f"unknown colour class {key!r}")


def label_band(ax, y, xs, labels, classes, step=None):
    """One horizontal band of the rank-1 label along a sweep at height ``y``: a bar ``step`` wide (by default the grid's spacing)
    at every grid point, coloured by :func:`band_key` (``classes``: the name of the fixed point at each grid point, None where
    there is none). Returns the keys drawn."""
    xs = np.asarray(xs, float)
    if step is None:
        u = np.unique(xs)
        step = float(np.min(np.diff(u))) if u.size > 1 else 1.0
    keys = set()
    for x, lab, fixed_class in zip(xs, labels, classes):
        k = band_key(lab, fixed_class)
        c, h = band_style(k)
        ax.barh(
            y,
            step,
            left=x - step / 2,
            height=BAR_HEIGHT,
            color=c,
            linewidth=0,
            hatch=h,
            edgecolor="white" if h else None,
        )
        keys.add(k)
    return keys


def band_entries(keys):
    """The legend entries of the colour classes ``keys`` drawn in bands, in BAND_ORDER: (handles, names)."""
    from matplotlib.patches import Patch

    unknown = set(keys) - set(BAND_ORDER)
    if unknown:
        raise ValueError(f"colour classes without a place in the legend: {sorted(unknown)}")
    handles, names = [], []
    for k in sorted(keys, key=BAND_ORDER.index):
        c, h = band_style(k)
        handles.append(Patch(facecolor=c, hatch=h, edgecolor="white" if h else c))
        names.append(band_name(k))
    return handles, names


def band_legend(ax, keys, **kw):
    """The legend of the bands: one entry per colour class drawn (:func:`band_entries`)."""
    handles, names = band_entries(keys)
    return ax.legend(handles, names, **kw)
