"""The paper's sizes: every figure is drawn at the width it is printed at (the journal's two columns, 7 inches) with its text at one
set of sizes, so that the figures read alike side by side; a long legend entry is broken over lines rather than run over the
panel (:func:`wrap`). One exception: the paper's Fig. 1 is drawn 9.5 inches wide (scripts/make_paper_figures.py passes
plot_lorenz_route.py --width 9.5), so that its legends run on one line each."""

from __future__ import annotations

WIDTH = 7.0  # inches: the journal's two columns
TEXT = 13.0  # the axes' names, the panels' titles and letters
TICK = 12.0  # the tick labels
LEGEND = 11.5  # the legends
SMALL = 11.0  # where room is short: the tick labels of a panel in (x, y, z), the names of the strips


def use(plt):
    """Set matplotlib's default sizes to the paper's."""
    plt.rcParams.update(
        {
            "font.size": TEXT,
            "axes.labelsize": TEXT,
            "axes.titlesize": TEXT,
            "xtick.labelsize": TICK,
            "ytick.labelsize": TICK,
            "legend.fontsize": LEGEND,
            "figure.titlesize": TEXT,
        }
    )


def wrap(text, width, sep=" "):
    """``text`` broken over lines of about ``width`` characters (a piece longer than that keeps its own line), only at ``sep``: a
    space breaks between any two words, ", " between the items of a list (the comma stays at the end of the line); a formula in
    $...$ is never split."""
    parts = text.split("$")
    held = "$".join(p.replace(sep, "\0") if k % 2 == 0 else p for k, p in enumerate(parts))  # odd parts: inside $...$
    lines, line = [], ""
    for piece in held.split("\0"):
        joined = piece if not line else line + sep + piece
        if line and len(joined) > width:
            lines.append(line + sep.rstrip())
            line = piece
        else:
            line = joined
    lines.append(line)
    return "\n".join(lines)
