"""Fig. 2, the labels of the Rossler plane: their order in a legend and their colours (a chaotic point by the kind of its
first-return map where a sections run gives one); the target's stable equilibrium a row of a plane rests on; and the three runs of
the line c = 5, as its figure and its animation name them."""

from __future__ import annotations

import numpy as np

# the kind of a chaotic point's first-return map (sections.csv), as the planes draw it: spiral, screw and funnel by name, banded,
# scattered and monotone as 'other'. A point whose sections run found no section (too few crossings) or lost its orbit is drawn as
# 'other' too, pending a decision on how to show it
CHAOS_KINDS = {
    "spiral": "chaotic: spiral",
    "screw": "chaotic: screw",
    "funnel": "chaotic: funnel",
    "banded": "chaotic: other",
    "scattered": "chaotic: other",
    "monotone": "chaotic: other",
    "no section": "chaotic: other",
    "diverged": "chaotic: other",
}
ORDER = [
    "fixed point",
    "period-1",
    "period-2",
    "period-4",
    "period-8",
    "period-3",
    "period-5",
    "period-6",
    "period-7",
    "chaotic: spiral",
    "chaotic: screw",
    "chaotic: funnel",
    "chaotic: other",
    "chaotic",
    "unresolved",
    "diverged",
]
COLOURS = {
    "fixed point": "#1f4e9c",
    "period-1": "#2ca02c",
    "period-2": "#f0b400",
    "period-3": "#17becf",
    "period-4": "#e377c2",
    "period-5": "#8c564b",
    "period-6": "#bcbd22",
    "period-7": "#9edae5",
    "period-8": "#ff7f0e",
    "chaotic: spiral": "#e8846b",
    "chaotic: screw": "#c0392b",
    "chaotic: funnel": "#7a1b12",
    "chaotic: other": "#f5c6b8",
    "chaotic": "#c0392b",
    "unresolved": "#8e44ad",
    "diverged": "0.82",
}
# the runs of the line c = 5 (the c_line runs) and how their panels are named: the target, the RC (the mixture of the triangle's
# vertex models) and the baseline with a random input layer
LINE_PANELS = (
    ("truth", "target"),
    ("mixture", "RC: three records mixed"),
    ("baseline", "baseline: random input layer"),
)


def colour(label):
    """The colour of a label: its own, period-8's for a longer period."""
    if label in COLOURS:
        return COLOURS[label]
    elif str(label).startswith("period"):
        return COLOURS["period-8"]
    else:
        raise ValueError(f"no colour for the label {label!r}")


def stable_equilibrium(row):
    """The stable equilibrium a row of plane.csv rests on (the target where its record leaves), the inner P2 before the outer
    P1: its (x, y, z), or None when neither is stable (an equilibrium the run did not find has no stability in the table, and
    a table whose rows never found it no column for it)."""
    for name in ("P2", "P1"):
        if row.get(f"{name}_stable") is True:
            return np.array([row[f"{name}_x"], row[f"{name}_y"], row[f"{name}_z"]], float)
    return None
