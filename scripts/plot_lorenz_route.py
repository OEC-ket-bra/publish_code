"""The Lorenz route from the committed metrics of the ``lorenz_full`` runs (Fig. 1) or of the ``lorenz_partial`` runs (Fig. 3: the
loop reads out x alone, the ordinate of the bifurcation diagram is then the maxima of |x| and a fixed point is drawn at its |x|), one
figure per method:
the line (the models of two record sets mixed along rho-hat, the RC's rho; the target laid under it at rho = rho-hat) -> fig1_line, and the gain (the model of one record
set at feedback gain eps) -> fig1_gain. With ``--orbits``, the line's figure opens with a row of panels in (x, y, z), all in one box:
the records at each training point (the target's equilibria on them) and the RC's rank-1 attractor at each rho of ``--orbits`` (raw/
tails.npz; the RC's origin and C+- on it), those rho marked above the diagram. Then four panels:
    (a) the bifurcation diagram: z maxima of the rank-1 attractor (colour = label), the target's (grey:
        the attractor's maxima, or z of its stable origin or C+- below the chaos), the RC's origin (diamonds), C+ and C- (dots)
        at their z (filled = stable, hollow = unstable; its other fixed points are not drawn),
        the training points (black lines), the target's pitchfork, homoclinic explosion, chaotic attractor and Hopf (dashed), the
        RC's (dotted; its
        homoclinic explosion shaded between the grid points where the origin's unstable branch changes side -- Fig. 1 only: the
        figures of Fig. 3 do not show the separatrix method's reading, plotting.lorenz.SHOWS_SEPARATRIX)
    (b) the three Lyapunov exponents of the rank-1 attractor: the RC's (colour and marker = exponent) and the target's (grey lines); symlog
    (c) the eigenvalues of the closed loop A + W_in W_out along the sweep: the N - 3 that training leaves where A_0 has them (grey,
        spectrum.csv) and the three it moves at every point (colour = the sweep variable), with the unit circle. For the baseline with
        a random input layer, which moves every eigenvalue: grey = the closed loop's eigenvalues inside the disc of A_0 at the
        training points' models, colour = those outside that disc at every point, the disc drawn dashed
    (d) the root locus: the moving eigenvalues enlarged (colour = the sweep variable), the training points marked; the part of (c)
        it enlarges is framed there and joined to it
The line's figure also carries two bands under (b): the rank-1 label at every grid point, the target's above the RC's (a fixed point
by its name: C+-, the origin, other), so that the diverged and unresolved points are seen too. The panels are lettered in
order, (a) the first of the row in (x, y, z) when there is one.
    python scripts/plot_lorenz_route.py [--line lorenz_full_observe/line --gain lorenz_full_observe/gain --truth lorenz_full_observe/truth]
        [--orbits 24.4 28] [--no-spectra] [--out lorenz_full_observe] [--prefix fig1]  ->  figures/<out>/<prefix>_<run>.png and .pdf
        (<run> = the run's name: line, gain, line_random, ...; --no-spectra leaves out (c) and (d))
    python scripts/plot_lorenz_route.py --line lorenz_partial_observe/line --gain none --out lorenz_partial_observe --prefix fig3
        (Fig. 3: the target is Fig. 1's, laid under the line by its maxima of |x|)
    python scripts/plot_lorenz_route.py --line none --gain none --reference lorenz_full_observe/gain_reference --no-spectra
        (the gain's reference, the Lorenz system plus kappa E along eps, drawn as the gain is)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting import paper, space  # noqa: E402
from plotting.files import OUTPUTS, figure_dir, read_csv, save_figure  # noqa: E402
from plotting.lorenz import (  # noqa: E402
    ORDINATE,
    RC_EVENTS_BLUE,
    RHO_HAT,
    SHOWS_SEPARATRIX,
    c_pm,
    event_marks,
    events_text,
    gain_scale,
    height,
    line_section,
    load,
    model_exponent,
    model_name,
    not_far,
    random_input_layer,
    readout,
    run_grid,
    saturation_limit,
    sweep_axis,
    sweep_name,
    tails_of,
    target_exponent,
)
from plotting.placement import data_points, emptiest  # noqa: E402
from plotting.style import LE_STYLE, LEG, band_legend, colour, label_band  # noqa: E402

# --------------------------------------------------------------------------------------------- (a) the bifurcation diagram


def draw_target(ax, truth, section):
    """The target, laid under the RC in grey: the maxima of its rank-1 attractor and, where it rests on them, its stable origin
    and C+-."""
    for q in truth["maxima"]:
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        if v.size and q["source"] == "rank1" and q["label"] != "fixed point":
            ax.scatter(np.full(v.size, q["x"]), v, s=1.0, color="0.72", linewidths=0, rasterized=True)
    for f in truth["fps"]:
        if not f["stable"]:
            continue
        if f["class"] == "origin":  # a diamond, as the RC's origin
            ax.plot(f["x"], height(readout(f), section), space.marker_of("origin"), color="0.72", ms=1.6, mew=0)
        elif f["class"] == "mirror pair":
            ax.plot(f["x"], height(readout(f), section), ".", color="0.72", ms=2.5)


def draw_maxima(ax, d):
    """The maxima of the RC's rank-1 attractor at every grid point, coloured by its label; a fixed point has none (the RC's fixed
    points are drawn as their C+- markers). Returns the labels drawn, in the order they are met."""
    labels = []
    for q in d["maxima"]:
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        if not v.size or q["source"] != "rank1" or q["label"] == "fixed point":
            continue
        ax.scatter(np.full(v.size, q["x"]), v, s=1.4, color=colour(q["label"]), linewidths=0, rasterized=True)
        if q["label"] not in labels:
            labels.append(q["label"])
    return labels


FIXED_POINT_MARK = {
    "ms": 1.4,
    "mew": 0.3,
}  # the RC's origin and C+-: small, with a thin edge, so that neighbouring grid points stay apart


def rc_fixed_points(d, x):
    """The RC's fixed points drawn at the grid point x, in the diagram and on its attractor: its origin and its C+- (:func:`c_pm`).
    [(kind, readout, stable)], the kinds as plotting.space names them (the origin, C+-)."""
    origin = [("origin", readout(f), bool(f["stable"])) for f in d["fps"] if f["x"] == x and f["class"] == "origin"]
    return origin + [("C+-", r, stable) for r, stable in c_pm(d["fps"], x, saturation_limit(d))]


def draw_fixed_points(ax, d, grid, section):
    """The RC's origin (diamonds) and its C+ and C- (dots) at every grid point: filled black = stable, filled white = unstable.
    Returns the heights they are drawn at, and the set of (kind, stable) drawn (for the legend: :func:`fixed_point_entries`)."""
    heights, drawn = [], set()
    for x in grid:
        for kind, r, stable in rc_fixed_points(d, x):
            ax.plot(
                x, height(r, section), space.marker_of(kind), color="k", mfc="k" if stable else "w", **FIXED_POINT_MARK
            )
            heights.append(height(r, section))
            drawn.add((kind, stable))
    return heights, drawn


def reference_lines(ax, d, truth, method, train_points):
    """The vertical marks of a panel along the sweep: the training points (black), along rho the target's events read off its own
    run (``truth``, when it is laid under the sweep; dashed, :func:`event_marks`),
    the RC's pitchfork, Hopf points and onset of chaos (dotted) and, in the figures that show it, the RC's homoclinic explosion
    (shaded between the grid points where the origin's unstable branch changes side)."""
    ev = d["events"]
    for v in train_points:
        ax.axvline(v, color="k", lw=0.8)
    if method == "line" and truth is not None:
        for v in event_marks(truth["events"]):
            ax.axvline(v, color="0.45", lw=0.6, ls="--")
    if ev.get("pitchfork") is not None:
        ax.axvline(ev["pitchfork"], color=RC_EVENTS_BLUE, lw=0.6, ls=":")
    for v in ev.get("hopf") or []:
        ax.axvline(v, color=RC_EVENTS_BLUE, lw=0.6, ls=":")
    if ev.get("chaos_from") is not None:
        ax.axvline(ev["chaos_from"], color=RC_EVENTS_BLUE, lw=0.6, ls=":")
    if SHOWS_SEPARATRIX[d["snap"]["config"]["kind"]]:
        for x0, x1 in ev.get("homoclinic") or []:
            ax.axvspan(x0, x1, color=RC_EVENTS_BLUE, alpha=0.18, lw=0)


EVENTS_WIDTH = 80  # a legend line of a run's events is broken between its events at about this many characters


def event_lines(d, truth, method):
    """The legend entries of the events' marks: the target's (dashed; along rho, read off its own run ``truth``) and the RC's
    (dotted)."""
    from matplotlib.lines import Line2D

    lines = []
    if method == "line" and truth is not None:
        text = f"target: {events_text(truth['events'], True, run_grid(truth))}"
        lines.append(Line2D([], [], color="0.45", lw=0.8, ls="--", label=paper.wrap(text, EVENTS_WIDTH, ", ")))
    separatrix = SHOWS_SEPARATRIX[d["snap"]["config"]["kind"]]
    text = f"{model_name(d)}: {events_text(d['events'], separatrix, run_grid(d))}"
    lines.append(Line2D([], [], color=RC_EVENTS_BLUE, lw=0.8, ls=":", label=paper.wrap(text, EVENTS_WIDTH, ", ")))
    return lines


def legend_prefix(d, truth):
    """What starts a legend entry of (a) for the swept system: its name (the RC, or the gain's reference) where the target is laid
    under it, so that the two are told apart; nothing where it is drawn alone."""
    return f"{model_name(d)}: " if truth is not None else ""


def label_entries(labels, truth, prefix):
    """The legend entries of (a) for the attractors: one per label of the swept system (the periods together; a diverged point has
    no maxima; ``prefix``, :func:`legend_prefix`, starts them), and the target. [(handle, text)]."""
    from matplotlib.lines import Line2D

    order = ("chaotic", "fixed point", "unresolved", "diverged")
    entries, shown = [], []
    for lab in sorted(labels, key=lambda v: order.index(v) if v in order else 1.5):
        name = "period-k" if str(lab).startswith("period") else lab  # the periods share one colour, so one entry
        if lab != "diverged" and name not in shown:
            entries.append((Line2D([], [], ls="", marker="s", color=colour(lab), ms=6), f"{prefix}{name}"))
            shown.append(name)
    if truth is not None:
        entries.append((Line2D([], [], ls="", marker="o", color="0.72", ms=3.5, mew=0), "target"))
    return entries


def fixed_point_entries(drawn, prefix):
    """The legend entries of (a) for the swept system's origin and C+- (``drawn``, the (kind, stable) of the marks drawn:
    :func:`draw_fixed_points`): one per kind, the origin first, its marks side by side -- stable then unstable, those drawn --
    and named in the same order; ``prefix`` (:func:`legend_prefix`) starts them. [(handle, text)]."""
    from matplotlib.lines import Line2D

    entries = []
    for kind in ("origin", "C+-"):
        states = [stable for stable in (True, False) if (kind, stable) in drawn]
        if not states:
            continue
        marks = tuple(
            Line2D([], [], ls="", marker=space.marker_of(kind), color="k", mfc="k" if s else "w", ms=3.5, mew=0.5)
            for s in states
        )
        names = ", ".join("stable" if s else "unstable" for s in states)
        entries.append((marks, f"{prefix}{space.KIND_NAMES[kind]} ({names})"))
    return entries


HEADROOM = (
    1.25  # the top of (a)'s ordinate, this many times the highest maximum: room for the legend above the attractors
)


def set_diagram_height(ax, d, truth, heights):
    """The range of the ordinate, from the maxima of the attractors that do not lie far above the rest (the RC's and the target's)
    and from the RC's C+-; where every attractor of the sweep is a fixed point, from the heights of the fixed points drawn
    (``heights``) that do not lie far above the rest. A far attractor or fixed point is marked at the top edge instead
    (:func:`mark_far`). Returns the top."""
    sets = [
        np.atleast_1d(q["values"])
        for dd in (d, truth)
        if dd
        for q in dd["maxima"]
        if q["values"] is not None and np.size(q["values"]) and q["label"] != "fixed point"
    ]
    if sets:
        near = [float(np.max(v)) for v in not_far(sets)]
        zmax = max(max(near), max([z for z in heights if z < 1.5 * max(near)], default=1.0))
    else:  # no attractor but fixed points: the fixed points set the scale (the origin, at 0, does not)
        zmax = max([float(v[0]) for v in not_far([np.atleast_1d(z) for z in heights if z > 0.0])], default=1.0)
    ytop = HEADROOM * zmax
    ax.set_ylim(min(-2.0, min(heights, default=0.0) - 1.0), ytop)
    return ytop


def mark_far(ax, d, grid, section, ytop, prefix):
    """A triangle at the top edge at every grid point where the RC's attractor or one of its C+- lies above the axis; ``prefix``
    starts its legend entry (:func:`legend_prefix`). Returns the entry, [(handle, text)] (none when nothing is above)."""
    saturation = saturation_limit(d)
    far = [
        (q["x"], float(np.median(np.atleast_1d(q["values"]))))
        for q in d["maxima"]
        if q["source"] == "rank1"
        and q["values"] is not None
        and np.size(q["values"])
        and float(np.max(np.atleast_1d(q["values"]))) > ytop
    ]
    far += [
        (x, height(r, section)) for x in grid for r, _ in c_pm(d["fps"], x, saturation) if height(r, section) > ytop
    ]
    if not far:
        return []
    fx = sorted({x for x, _ in far})
    fz = [z for _, z in far]
    (mark,) = ax.plot(fx, np.full(len(fx), 0.985 * ytop), "^", color="k", ms=4)
    return [
        (mark, paper.wrap(f"{prefix}attractor above the axis ({ORDINATE[section]} {min(fz):.0f}-{max(fz):.0f})", 20))
    ]


def diagram(ax, d, truth, method, grid, train_points, marks, tag):
    """(a) the bifurcation diagram of a sweep: the target (``truth``, or None) under the RC, the RC's C+-, the marks of the
    events (their legend, too long for (a), under the figure: :func:`figure_legends`), the training points named above the
    axis. ``tag`` is the panel's letter."""
    section = d["snap"]["config"]["classifier"]["section"]
    if truth is not None:
        draw_target(ax, truth, section)
    from matplotlib.legend_handler import HandlerTuple

    labels = draw_maxima(ax, d)
    heights, drawn = draw_fixed_points(ax, d, grid, section)
    reference_lines(ax, d, truth, method, train_points)
    prefix = legend_prefix(d, truth)
    ax.set_ylabel(f"{ORDINATE[section]} maxima")
    panel_letter(ax, tag)
    ytop = set_diagram_height(ax, d, truth, heights)
    entries = label_entries(labels, truth, prefix) + fixed_point_entries(drawn, prefix)
    entries += mark_far(ax, d, grid, section, ytop, prefix)
    # the line's legend in two columns above the attractors; the gain's in one, left of them (they fill eps above 1). An entry of
    # two marks (stable, unstable) draws them side by side
    legend = ax.legend(
        [h for h, _ in entries],
        [t for _, t in entries],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        ncol={"line": 2, "gain": 1, "reference": 1}[method],
        labelspacing=0.25,
        borderaxespad=0.0,
        **LEG,
    )
    emptiest(
        ax, legend, data_points(ax), avoid=[LETTER_BOX], prefer="top"
    )  # where the data leave room, as high as can be
    for v, mark in zip(train_points, marks):
        ax.text(v, 1.0, mark, transform=ax.get_xaxis_transform(), ha="center", va="bottom")


LETTER_BOX = (0.0, 0.7, 0.07, 1.0)  # where a panel's letter is, in the panel's fractions: no legend there


def panel_letter(ax, tag, x=0.008):
    """The panel's letter ``tag`` in its upper left corner."""
    ax.text(x, 0.97, f"({tag})", transform=ax.transAxes, va="top")


# ------------------------------------------------------------------------- (b) the Lyapunov exponents, and the bands under it


def exponents(ax, d, truth, method, train_points, tag):
    """(b) the three Lyapunov exponents of the rank-1 attractor along the sweep: the RC's (markers) and the target's (grey lines,
    broken where the target rests on a fixed point), on a symlog axis; the same vertical marks as (a). ``tag`` is the panel's
    letter."""
    reference_lines(ax, d, truth, method, train_points)
    from matplotlib.lines import Line2D

    targets, models, xy = [], [], []  # the legend's rows: the target's exponents, the RC's
    for j, (c, marker, line) in enumerate(LE_STYLE):
        if truth is not None:
            tl = target_exponent(truth["points"], j + 1)
            if np.isfinite(tl[:, 1]).any():
                targets += ax.plot(tl[:, 0], tl[:, 1], line, color="0.55", lw=1.0, label=f"$\\lambda_{j + 1}$")
                xy.append(tl)
        ml = model_exponent(d["points"], j + 1)
        if ml.size:
            # the RC's exponents told apart from the target's by a hat, as its parameter is; the gain's reference is a flow's
            name = f"$\\hat\\lambda_{j + 1}$" if model_name(d) == "RC" else f"$\\lambda_{j + 1}$"
            models += ax.plot(ml[:, 0], ml[:, 1], marker, color=c, ms=1.8, mew=0.3, label=name)
            xy.append(ml)
    ax.set_yscale("symlog", linthresh=1.0, linscale=1.2)
    ax.set_ylim(-40, 2.5)
    ax.set_yticks([-30, -10, -3, -1, 0, 1, 2])
    ax.axhline(0.0, color="0.85", lw=0.5, zorder=0)
    ax.set_ylabel(paper.wrap("Lyapunov exponents", 10))
    rows = [("target", targets), (model_name(d), models)] if targets else [(model_name(d), models)]
    heads = [Line2D([], [], ls="", marker="", label=name) for name, _ in rows]  # a row's name, in the first column
    columns = [heads] + [list(col) for col in zip(*(hs for _, hs in rows))]
    legend = ax.legend(
        handles=[h for col in columns for h in col],
        ncol=len(columns),
        markerscale=2.0,
        handlelength=1.4,
        labelspacing=0.1,
        borderaxespad=0.0,
        **{**LEG, "columnspacing": 0.8},
    )
    panel_letter(ax, tag)
    if xy:  # where the exponents leave room
        emptiest(ax, legend, np.vstack(xy), avoid=[LETTER_BOX])


def bands(ax, d, truth, train_points, xlabel):
    """The bands under (b): the rank-1 label at every grid point, the target's (above) and the RC's (below), a fixed point painted
    by its name -- so that the diverged and unresolved points, which have no mark in (a), are seen too. Their legend under the
    axis' name, and under it the legend of the events' marks (:func:`event_lines`), which is too long for (a)."""
    keys = set()
    if truth is not None:
        tp = truth["points"]
        keys |= label_band(
            ax, 1.0, [p["x"] for p in tp], [p["label"] for p in tp], [p["fixed_point_class"] for p in tp]
        )
    pts = d["points"]
    keys |= label_band(ax, 0.0, [p["x"] for p in pts], [p["label"] for p in pts], [p["fixed_point_class"] for p in pts])
    for v in train_points:
        ax.axvline(v, color="k", lw=0.8)
    ax.set_yticks([0.0, 1.0] if truth is not None else [0.0])
    ax.set_yticklabels(["RC", "target"] if truth is not None else ["RC"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.5, 1.5 if truth is not None else 0.5)
    ax.set_xlabel(xlabel)
    return keys


def figure_legends(ax, keys, events):
    """Under the axis' name of ``ax``, the lowest panel on the sweep's axis, centred on the figure (so that a wide legend stays
    inside its width): the legend of the bands' colour classes ``keys`` in two rows (when the figure has bands), and under it the
    events' lines ``events``, one per row."""
    from matplotlib.transforms import blended_transform_factory, offset_copy

    fig = ax.get_figure()
    drop = -(paper.TICK + paper.TEXT + 12.0)  # points: the tick labels and the axis' name above the legend
    under = blended_transform_factory(fig.transFigure, offset_copy(ax.transAxes, fig, y=drop, units="points"))
    if not keys:  # a legend of the figure: the axes keep their own
        fig.legend(handles=events, loc="upper center", bbox_to_anchor=(0.5, 0.0), bbox_transform=under, ncol=1, **LEG)
        return
    rows = dict(ncol=-(-len(keys) // 2), loc="upper center", bbox_to_anchor=(0.5, 0.0), bbox_transform=under)
    first = band_legend(ax, keys, **rows, **LEG)
    fig.canvas.draw()  # where the first legend is, to put the second under it
    box = first.get_window_extent().transformed(fig.transFigure.inverted())
    fig.legend(handles=events, loc="upper center", bbox_to_anchor=(0.5, box.y0), ncol=1, **LEG)


# ---------------------------------------------------------- (c) the closed loop's spectrum along the sweep, (d) the root locus


def sweep_colours(grid):
    """The colour map of the sweep variable, shared by (c), (d) and the colour bar: (colour map, normalisation)."""
    import matplotlib.pyplot as plt

    return plt.get_cmap("viridis"), plt.Normalize(grid.min(), grid.max())


def moving_eigenvalues(d):
    """The eigenvalues of the closed loop that move along the sweep (root_locus.csv): (the grid point of each, the eigenvalues)."""
    return np.array([q["x"] for q in d["locus"]]), np.array([complex(q["re"], q["im"]) for q in d["locus"]])


def unit_circle(ax):
    """The unit circle: a multiplier outside it is an unstable direction of the closed loop."""
    th = np.linspace(0.0, 2.0 * np.pi, 720)
    ax.plot(np.cos(th), np.sin(th), color="0.6", lw=0.6, label="unit circle")


SPECTRUM_WIDTH = 16  # the legend entries of (c) are broken at about this many characters


def spectrum(ax, d, grid, tag):
    """(c) the eigenvalues of the closed loop along the sweep: those training leaves where A_0 has them (grey) and those it moves
    (colour = the sweep variable). With a random input layer, which moves every eigenvalue: the disc of A_0 (dashed), the closed
    loop's eigenvalues inside it at the training points' models (grey), and those outside it at every point (colour). ``tag`` is
    the panel's letter."""
    cmap, norm = sweep_colours(grid)
    random_layer = random_input_layer(d)
    radius = float(d["snap"].get("reservoir", {}).get("spectral_radius", 0.0))
    fixed = (
        np.array([complex(r["re"], r["im"]) for r in d["spectrum"] if not r["moved_by_training"]])
        if d["spectrum"]
        else np.zeros(0, complex)
    )
    lx, le = moving_eigenvalues(d)
    unit_circle(ax)
    if random_layer:
        th = np.linspace(0.0, 2.0 * np.pi, 720)
        ax.plot(
            radius * np.cos(th),
            radius * np.sin(th),
            color="0.3",
            lw=0.6,
            ls="--",
            label=f"disc of $A_0$ ($|\\mu|$ = {radius:g})",
        )
    if fixed.size:
        ax.scatter(
            fixed.real,
            fixed.imag,
            s=2.5,
            color="0.4",
            linewidths=0,
            label=paper.wrap(
                "inside the disc ($W_{\\rm cl}$ at the training points)"
                if random_layer
                else f"{fixed.size} not shifted by training",
                SPECTRUM_WIDTH,
            ),
        )
    ax.scatter(
        le.real,
        le.imag,
        c=cmap(norm(lx)),
        s=4,
        linewidths=0,
        label=paper.wrap("outside the disc" if random_layer else "the 3 shifted by training", SPECTRUM_WIDTH),
    )
    R = max(1.12, float(np.max(np.abs(le))) + 0.06)
    ax.set_aspect("equal")
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_xlabel("Re", labelpad=1)
    ax.set_ylabel("Im", labelpad=0)
    ax.legend(loc="lower left", markerscale=2.0, labelspacing=0.25, **LEG)
    panel_letter(ax, tag, x=0.03)


def root_locus(fig, ax, d, grid, train_points, marks, name, tag):
    """(d) the root locus: the shifting eigenvalues enlarged (colour = the sweep variable ``name``, with its colour bar), those at
    the training points marked. ``tag`` is the panel's letter."""
    import matplotlib.pyplot as plt

    cmap, norm = sweep_colours(grid)
    lx, le = moving_eigenvalues(d)
    unit_circle(ax)
    ax.scatter(le.real, le.imag, c=cmap(norm(lx)), s=4, linewidths=0)
    for v, marker, mark in zip(train_points, ("s", "D"), marks):
        near = grid[int(np.argmin(np.abs(grid - v)))]
        e = le[lx == near]
        ax.plot(e.real, e.imag, marker, color="k", mfc="none", ms=6, mew=0.8, label=mark)
    span = max(np.ptp(le.real), np.ptp(le.imag), 0.05)
    cx, cy = 0.5 * (le.real.min() + le.real.max()), 0.0
    ax.set_xlim(cx - 0.6 * span, cx + 0.6 * span)
    ax.set_ylim(cy - 0.6 * span, cy + 0.6 * span)
    ax.set_aspect("equal")
    ax.set_xlabel("Re", labelpad=1)
    ax.set_ylabel("Im", labelpad=0)
    ax.legend(loc="lower left", labelspacing=0.25, **LEG)
    panel_letter(ax, tag, x=0.03)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(name, rotation=0, labelpad=8)


# ------------------------------------------------------------------------------------------- the row of panels in (x, y, z)

SPACE_ZOOM = 1.3  # the box of a panel in (x, y, z), this many times matplotlib's size in its cell
SPACE_TITLE_PAD = -4.0  # points: a panel's title drawn down onto the box's empty top corner


def on_grid(grid, x):
    """The grid point at ``x`` (a value given on the command line must be one)."""
    g = float(grid[int(np.argmin(np.abs(grid - x)))])
    if abs(g - x) > 1e-6:
        raise SystemExit(f"--orbits: {x:g} is not a grid point of the run (the nearest is {g:g})")
    return g


def space_row(fig, spec, d, run, orbits, grid, tags, args):
    """The row of panels in (x, y, z), in one box: the records at each training point, then the RC's rank-1 attractor at each rho
    of ``orbits`` with the RC's origin and C+-. Returns [(rho, letter)] of the attractors' panels, to mark them on the diagram."""
    rows = read_csv(OUTPUTS / run / "metrics" / "records.csv")
    beta = float(d["snap"]["config"]["data"]["beta"])
    train_points = [float(v) for v in d["snap"]["config"]["train_points"]]
    tails = tails_of(run)
    records = {rho: space.records_at(rows, rho) for rho in train_points}
    attractors = {}
    for rho in orbits:
        x = on_grid(grid, rho)
        if round(x, 6) not in tails:
            raise SystemExit(
                f"--orbits: no orbit of the rank-1 attractor at rho = {x:g} in outputs/{run}/raw/tails.npz"
            )
        attractors[x] = tails[round(x, 6)]
    box = space.box_of([U for rs in records.values() for U, _ in rs] + list(attractors.values()))
    cells = spec.subgridspec(1, len(records) + len(attractors), wspace=0.1)
    marks, present, first = [], [], None  # present: whether each fixed point drawn on the row is stable
    for j, (rho, rs) in enumerate(records.items()):
        ax = fig.add_subplot(cells[j], projection="3d")
        first = first or ax
        present += space.draw_records(ax, rs, rho, beta)
        space.set_box(ax, box, args.elev, args.azim, zoom=SPACE_ZOOM, zlabel=not attractors and j == len(records) - 1)
        ax.set_title(f"({next(tags)}) training\n$\\rho$ = {rho:g}", pad=SPACE_TITLE_PAD)
    for j, (x, U) in enumerate(attractors.items()):
        ax = fig.add_subplot(cells[len(records) + j], projection="3d")
        space.draw_orbit(ax, U, colour("chaotic"))
        present += [space.fixed_point(ax, r, stable, kind) for kind, r, stable in rc_fixed_points(d, x)]
        space.set_box(ax, box, args.elev, args.azim, zoom=SPACE_ZOOM, zlabel=j == len(attractors) - 1)
        tag = next(tags)
        ax.set_title(f"({tag}) RC\n{RHO_HAT} = {x:g}", pad=SPACE_TITLE_PAD)
        marks.append((x, tag))
    # the fixed points of every panel of the row, on its first: the target's on the records, the RC's on its attractors
    space.fixed_point_legend(first, present)
    return marks


def mark_orbits(ax, marks):
    """The rho of the attractors drawn in (x, y, z), named by their panels' letters above the diagram."""
    for x, tag in marks:
        ax.plot([x, x], [0.96, 1.0], color="k", lw=0.8, transform=ax.get_xaxis_transform(), clip_on=False)
        ax.text(x, 1.0, f"({tag})", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=paper.SMALL)


# ------------------------------------------------------------------------------------------------------------- the figure

# the heights of the figure's parts in inches, from the top: the row in (x, y, z), (a), (b), the bands, the spectra
HEIGHTS = {"space": 1.95, "diagram": 2.05, "exponents": 1.3, "bands": 0.4, "spectra": 2.45}
# the gaps under them: under the row (the marks above (a)), between two panels on one axis, under an axis' name, and under the
# axis' name and the legends there (the events', and the bands' above it) when the spectra follow
GAPS = {"space": 0.6, "shared": 0.07, "axis": 0.62, "events": 1.05, "bands": 1.65}
LEFT, RIGHT = 0.15, 0.99  # the panels' edges, as fractions of the figure's width (the axes' names to the left)


def stack(parts):
    """The parts of the figure from the top, [(name, height, gap under it)] in inches: the figure's height and each part's
    (bottom, top) as fractions of it."""
    total = sum(h + g for _, h, g in parts)
    where, top = {}, total
    for name, h, g in parts:
        where[name] = ((top - h) / total, top / total)
        top -= h + g
    return total, where


def spectra(fig, spec, d, grid, train_points, marks, method, tags):
    """(c) and (d) side by side in ``spec``; when (d) enlarges a part of (c), that part is framed and joined to (d) (the
    baseline's eigenvalues spread over the whole disc: (d) then shows as much as (c), and nothing is framed)."""
    bottom = spec.subgridspec(1, 2, wspace=0.3)
    axc = fig.add_subplot(bottom[0])
    axd = fig.add_subplot(bottom[1])
    spectrum(axc, d, grid, next(tags))
    root_locus(fig, axd, d, grid, train_points, marks, sweep_name(method), next(tags))
    (c0, c1), (d0, d1) = axc.get_xlim(), axd.get_xlim()
    (e0, e1), (f0, f1) = axc.get_ylim(), axd.get_ylim()
    if c0 <= d0 and d1 <= c1 and e0 <= f0 and f1 <= e1:
        axc.indicate_inset_zoom(axd, edgecolor="0.25", alpha=0.9, lw=0.6)


def draw(d, truth, method, args, run=None, orbits=()):
    """The figure of one sweep (``d``, a line or a gain, read from outputs/``run``; ``truth``, the target laid under a line, or
    None): the row in (x, y, z) above a line when ``orbits`` are given, (a) and (b) on the sweep's axis, the bands under them for
    a line, (c) and (d) below unless ``args.no_spectra``."""
    import matplotlib.pyplot as plt

    xlabel, train_points, marks = sweep_axis(d, method)
    grid = np.array(sorted({p["x"] for p in d["points"]}))
    has_bands = method == "line"  # the line's figure carries the bands of the rank-1 label, the target's above the RC's
    has_space = method == "line" and len(orbits) > 0  # the gain's figure has no row in (x, y, z)
    has_spectra = not args.no_spectra
    # the lowest panel on the sweep's axis names it, and the legends of the bands and the events are under that name
    under_lowest = (GAPS["bands"] if has_bands else GAPS["events"]) if has_spectra else GAPS["axis"]
    parts = [("space", HEIGHTS["space"], GAPS["space"])] if has_space else []
    parts += [("diagram", HEIGHTS["diagram"], GAPS["shared"])]
    if has_bands:
        parts += [("exponents", HEIGHTS["exponents"], GAPS["shared"]), ("bands", HEIGHTS["bands"], under_lowest)]
    else:
        parts += [("exponents", HEIGHTS["exponents"], under_lowest)]
    parts += [("spectra", HEIGHTS["spectra"], GAPS["axis"])] if has_spectra else []
    height, where = stack(parts)
    fig = plt.figure(figsize=(args.width, height))

    def cell(name, left=LEFT, right=RIGHT):
        return fig.add_gridspec(1, 1, left=left, right=right, bottom=where[name][0], top=where[name][1])[0]

    tags = iter("abcdefghij")
    # the row in (x, y, z) above the diagram, over the figure's whole width (the diagram's labels included)
    orbit_marks = space_row(fig, cell("space", 0.025, 0.95), d, run, orbits, grid, tags, args) if has_space else []
    axa = fig.add_subplot(cell("diagram"))
    axb = fig.add_subplot(cell("exponents"), sharex=axa)
    axl = fig.add_subplot(cell("bands"), sharex=axa) if has_bands else None
    if method in ("gain", "reference"):  # eps above 1, where the attractors are, drawn wider than below it
        gain_scale(axa, grid.min(), grid.max())
    elif method != "line":
        raise ValueError(f"unknown method {method!r}")
    axa.set_xlim(grid.min() - 0.01 * np.ptp(grid), grid.max() + 0.01 * np.ptp(grid))  # before (b) places its legend
    diagram(axa, d, truth, method, grid, train_points, marks, next(tags))
    mark_orbits(axa, orbit_marks)
    exponents(axb, d, truth, method, train_points, next(tags))
    plt.setp(axa.get_xticklabels(), visible=False)
    if has_bands:
        plt.setp(axb.get_xticklabels(), visible=False)
        keys = bands(axl, d, truth, train_points, xlabel)
    else:  # without the bands the exponents' panel is the lowest on the sweep's axis and names it
        axb.set_xlabel(xlabel)
        keys = set()
    if has_spectra:  # the colour bar's name to the right of the panels
        spectra(fig, cell("spectra", right=0.9), d, grid, train_points, marks, method, tags)
    figure_legends(axl if has_bands else axb, keys, event_lines(d, truth, method))  # the last: put where the panels are
    return fig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", default="lorenz_full_observe/line")
    ap.add_argument("--gain", default="lorenz_full_observe/gain")
    ap.add_argument("--truth", default="lorenz_full_observe/truth")
    ap.add_argument(
        "--reference",
        default="none",
        help="the gain's reference (the Lorenz system plus kappa E along eps), drawn as the gain is: lorenz_full_observe/gain_reference",
    )
    ap.add_argument("--out", default="lorenz_full_observe")
    ap.add_argument("--prefix", default="fig1", help="the figure's name starts with this (fig3 for the runs of Fig. 3)")
    ap.add_argument(
        "--orbits",
        type=float,
        nargs="*",
        default=[],
        help="rho of the RC's attractors drawn in (x, y, z) above the line's figure, after the training data (none: no such row)",
    )
    ap.add_argument("--elev", type=float, default=22.0, help="the view of the panels in (x, y, z): elevation")
    ap.add_argument("--azim", type=float, default=-58.0, help="the view of the panels in (x, y, z): azimuth")
    ap.add_argument("--no-spectra", action="store_true", help="leave out (c) and (d), the closed loop's eigenvalues")
    ap.add_argument("--width", type=float, default=paper.WIDTH, help="inches (the heights of the parts: HEIGHTS)")
    ap.add_argument(
        "--out-file",
        default=None,
        help="write the figure to this path (without the extension) instead of figures/<out>/",
    )
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper.use(plt)
    out = figure_dir(args.out)
    # the target is laid under a line (both run along rho), its maxima on the line's section; the gain has no target along its axis
    drawn = [
        (m, run) for m, run in (("line", args.line), ("gain", args.gain), ("reference", args.reference)) if load(run)
    ]
    if args.out_file and len(drawn) != 1:
        raise SystemExit("--out-file names one figure: draw one run (the other 'none')")
    for method, run in drawn:
        d = load(run)
        under = load(args.truth, line_section(d)) if method == "line" else None
        fig = draw(d, under, method, args, run=run, orbits=args.orbits)
        z_names = [a.zaxis.label for a in fig.axes if hasattr(a, "zaxis")]  # the tight box leaves out a 3D axis's name
        saved = save_figure(fig, out / f"{args.prefix}_{Path(run).name}", args.out_file, extra_artists=z_names)
        plt.close(fig)
        shown = events_text(d["events"], SHOWS_SEPARATRIX[d["snap"]["config"]["kind"]], run_grid(d))
        print("saved", saved[0], f"| {model_name(d)}:", shown.replace("–", "-"))  # any console
    return 0


if __name__ == "__main__":
    sys.exit(main())
