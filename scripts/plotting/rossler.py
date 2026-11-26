"""Fig. 2, the labels of the Rossler plane: their order in a legend and their colours (a chaotic point by the kind of its
first-return map where a sections run gives one)."""

from __future__ import annotations

CHAOS_KINDS = {"spiral": "chaotic: spiral", "screw": "chaotic: screw", "funnel": "chaotic: funnel"}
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
    "saturated",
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
    "saturated": "0.45",
}


def colour(label):
    """The colour of a label: its own, period-8's for a longer period, black for a label without one."""
    if label in COLOURS:
        return COLOURS[label]
    elif str(label).startswith("period"):
        return COLOURS["period-8"]
    else:  # a label the figures have no colour for
        return "k"
