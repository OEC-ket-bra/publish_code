"""What every figure script shares: the colours of the orbit labels, the styles of the three exponents, the legend box, and the
readers of the committed tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUTPUTS = REPO / "outputs"
FIGURES = REPO / "figures"

LABEL_COLOURS = {
    "chaotic": "#c0392b",
    "fixed point": "#1f4e9c",
    "diverged": "0.6",
    "saturated": "0.4",
    "unresolved": "#8e44ad",
    "torus": "#16a085",
}
LE_STYLE = (
    ("#d81b60", "o", "-"),
    ("#2e7d32", "s", "--"),
    ("#6d4c41", "^", ":"),
)  # lambda_1, lambda_2, lambda_3: colour, RC marker, truth line style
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
    "other": "fixed point: other (no mirror image)",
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
    return LABEL_COLOURS.get(label, "#e67e22" if str(label).startswith("period") else "k")


def band_key(label, fixed_class=None):
    """The colour class of one grid point in a band of the rank-1 label: a fixed point by its name (when it has one), the periods
    together, the rest by their label."""
    if label == "fixed point" and fixed_class in FIXED_STYLE:
        return fixed_class
    return "period-k" if str(label).startswith("period") else label


def band_style(key):
    if key in FIXED_STYLE:
        return FIXED_STYLE[key]
    return ("#e67e22" if key == "period-k" else colour(key)), None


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
    """The legend of the bands: one entry per colour class drawn, in BAND_ORDER."""
    from matplotlib.patches import Patch

    handles, names = [], []
    for k in sorted(keys, key=lambda v: BAND_ORDER.index(v) if v in BAND_ORDER else len(BAND_ORDER)):
        c, h = band_style(k)
        handles.append(Patch(facecolor=c, hatch=h, edgecolor="white" if h else c))
        names.append(FIXED_NAMES.get(k, k))
    return ax.legend(handles, names, **kw)


def read_csv(path):
    """The rows of a metrics table as dicts: numbers as floats, '|'-joined lists as arrays, 'True'/'False' as bools, '' as None."""
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({k: _parse(v) for k, v in r.items()})
    return rows


def _parse(v):
    if v is None or v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    if "|" in v:
        parts = v.split("|")
        return (
            np.array([complex(x) for x in parts])
            if any(x.endswith("j") for x in parts)
            else np.array([float(x) for x in parts])
        )
    try:
        return float(v)
    except ValueError:
        try:
            return complex(v) if v.endswith("j") else v
        except ValueError:
            return v


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def figure_dir(experiment):
    d = FIGURES / experiment
    d.mkdir(parents=True, exist_ok=True)
    return d
