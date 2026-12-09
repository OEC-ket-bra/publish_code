"""The panels of the Lorenz route along a sweep, drawn alike by its figure (plot_lorenz_route.py) and its animation
(gif_lorenz_route.py): the sweep's axis (:func:`sweep_scale`); the bifurcation diagram (:func:`draw_diagram`: the RC's attractors by
label, the target laid under them in grey, the RC's origin and C+- thinned along the axis, the vertical marks of the training points
and the events, its legend's entries) and the legend lines of the events (:func:`event_lines`); the three Lyapunov exponents
(:func:`draw_exponents`); of the closed loop's eigenvalues the unit circle, the disc of A_0 and those training leaves in place; and
the RC's fixed points drawn on its attractor in (x, y, z) (:func:`rc_fixed_points`). Each adds its own: the figure the panels'
letters and where their legends go, the animation the cursor at its frame's point and the panels of that point. Nothing is computed
here: every number comes from a table (plotting.lorenz reads them).
"""

from __future__ import annotations

import numpy as np

from plotting import paper, space
from plotting.files import random_input_layer
from plotting.lorenz import (
    ORDINATE,
    RC_EVENTS_BLUE,
    c_pm,
    event_marks,
    events_text,
    gain_scale,
    height,
    line_section,
    model_exponent,
    model_name,
    not_far,
    readout,
    run_grid,
    saturation_limit,
    shown_chaos,
    shown_hopf,
    shows_separatrix,
    target_exponent,
    values_of,
)
from plotting.style import LE_STYLE, LE_TICKS, LEG, colour

# ----------------------------------------------------------------------------------------------------------- the sweep's axis

SWEEP_MARGIN = 0.01  # the sweep's axis reaches this share of its span beyond the first and the last grid point


def sweep_scale(ax, method, grid):
    """The sweep's axis on ``ax`` (and on the panels that share it): along the gain (and its reference) eps above 1, where the
    attractors are, drawn wider than below it (plotting.lorenz.gain_scale); along the line linear; a little beyond the grid at
    either end. Set before the panels are drawn: the fixed points' marks are thinned by their distance on it (:func:`spaced`),
    and a legend is placed by where the data lie on it."""
    if method in ("gain", "reference"):
        gain_scale(ax, grid.min(), grid.max())
    elif method == "line":
        pass  # matplotlib's linear axis
    else:
        raise ValueError(f"unknown method {method!r}")
    ax.set_xlim(grid.min() - SWEEP_MARGIN * np.ptp(grid), grid.max() + SWEEP_MARGIN * np.ptp(grid))


# ------------------------------------------------------------------------------------------------- the bifurcation diagram


def draw_target(ax, truth, section):
    """The target, laid under the RC in grey: the maxima of its rank-1 attractor and, where it rests on them, its stable origin
    and C+-."""
    for q in truth["maxima"]:
        v = values_of(q)
        if v.size and q["label"] != "fixed point":
            ax.scatter(np.full(v.size, q["x"]), v, s=1.0, color="0.72", linewidths=0, rasterized=True)
    for f in truth["fps"]:
        if not f["stable"]:
            continue
        if f["class"] == "origin":  # a diamond, as the RC's origin
            ax.plot(f["x"], height(readout(f), section), space.marker_of("origin"), color="0.72", ms=1.6, mew=0)
        elif f["class"] == "mirror pair":
            ax.plot(f["x"], height(readout(f), section), ".", color="0.72", ms=2.5)
        # not drawn (the Lorenz system has none: its fixed points are the origin and C+-)
        elif f["class"] in ("z-axis", "other"):
            pass
        else:
            raise ValueError(f"unknown class of fixed point {f['class']!r}")


def draw_maxima(ax, d):
    """The maxima of the RC's rank-1 attractor at every grid point, coloured by its label; a fixed point has none (the RC's fixed
    points are drawn as their marks: :func:`draw_fixed_points`), nor has a diverged point. Returns the labels drawn, in the order
    they are met."""
    labels = []
    for q in d["maxima"]:
        v = values_of(q)
        if not v.size or q["label"] == "fixed point":
            continue
        ax.scatter(np.full(v.size, q["x"]), v, s=1.4, color=colour(q["label"]), linewidths=0, rasterized=True)
        if q["label"] not in labels:
            labels.append(q["label"])
    return labels


# the RC's origin and C+-: large enough to tell a filled mark from a hollow one
FIXED_POINT_MARK = {"ms": 3.0, "mew": 0.4}
# the marks of one fixed point along the sweep at least this many mark sizes apart (:func:`spaced`)
FIXED_POINT_GAP = 1.4


def rc_fixed_points(d, x):
    """The RC's fixed points drawn at the grid point x, in the diagram and on its attractor: its origin and its C+- (:func:`c_pm`).
    [(kind, readout, stable)], the kinds as plotting.space names them (the origin, C+-)."""
    origin = [("origin", readout(f), bool(f["stable"])) for f in d["fps"] if f["x"] == x and f["class"] == "origin"]
    return origin + [("C+-", r, stable) for r, stable in c_pm(d["fps"], x, saturation_limit(d))]


def spaced(ax, marks):
    """Which of the marks of one fixed point along the sweep are drawn, so that they do not overlap: ``marks`` are (grid index,
    x, stable) in the order of x. A stretch of one stability without a break (consecutive grid points) keeps its first and last
    marks, and between them those at least FIXED_POINT_GAP mark sizes apart along the axis, so that every change of stability
    and every break is seen. Returns the indices into ``marks``."""
    if not marks:
        return []
    xs = np.array([[x, 0.0] for _, x, _ in marks])
    at = ax.transData.transform(xs)[:, 0] * 72.0 / ax.get_figure().dpi  # along the axis, in points
    gap = FIXED_POINT_GAP * FIXED_POINT_MARK["ms"]
    keep, start = [], 0
    for j in range(1, len(marks) + 1):
        if j < len(marks) and marks[j][0] == marks[j - 1][0] + 1 and marks[j][2] == marks[j - 1][2]:
            continue  # the stretch goes on
        stretch = list(range(start, j))  # one stability, no break: marks[start:j]
        kept = [stretch[0]]
        for k in stretch[1:-1]:
            if at[k] - at[kept[-1]] >= gap:
                kept.append(k)
        if len(stretch) > 1:
            if len(kept) > 1 and at[stretch[-1]] - at[kept[-1]] < gap:
                kept.pop()  # too near the stretch's last mark, which stays
            kept.append(stretch[-1])
        keep += kept
        start = j
    return keep


# the series of marks along the sweep (the origin, C+ and C-, each thinned on its own) and the kind of fixed point of each
SERIES_KINDS = {"origin": "origin", "C+": "C+-", "C-": "C+-"}


def draw_fixed_points(ax, d, grid, section):
    """The RC's origin (diamonds) and its C+ and C- (dots) along the sweep: filled black = stable, filled white = unstable; each
    of the three spaced along the axis so that its marks do not overlap (:func:`spaced`). Returns the heights of all the grid
    points' marks, and the set of (kind, stable) drawn (for the legend: :func:`fixed_point_entries`)."""
    series = {"origin": [], "C+": [], "C-": []}  # (grid index, x, stable, readout) of each, in the order of x
    for i, x in enumerate(grid):
        for kind, r, stable in rc_fixed_points(d, x):
            if kind == "origin":
                series["origin"].append((i, x, stable, r))
            elif kind == "C+-":
                series["C+" if r[0] > 0 else "C-"].append((i, x, stable, r))
            else:
                raise ValueError(f"unknown kind of fixed point {kind!r}")
    heights, drawn = [], set()
    for name, marks in series.items():
        kind = SERIES_KINDS[name]
        heights += [height(r, section) for _, _, _, r in marks]
        for k in spaced(ax, [(i, x, stable) for i, x, stable, _ in marks]):
            _, x, stable, r = marks[k]
            ax.plot(
                x, height(r, section), space.marker_of(kind), color="k", mfc="k" if stable else "w", **FIXED_POINT_MARK
            )
            drawn.add((kind, stable))
    return heights, drawn


def reference_lines(ax, d, truth, method, train_points):
    """The vertical marks of a panel along the sweep: the training points (black), along rho the target's events read off its own
    run (``truth``, when it is laid under the sweep; dashed, plotting.lorenz.event_marks), the RC's pitchfork, Hopf points (those
    its figures show, plotting.lorenz.shown_hopf) and chaotic attractor (the one its figures mark, plotting.lorenz.shown_chaos)
    (dotted) and, in the figures that show it, the RC's homoclinic explosion (shaded between the grid points where the origin's
    unstable branch changes side)."""
    ev = d["events"]
    for v in train_points:
        ax.axvline(v, color="k", lw=0.8)
    if method == "line" and truth is not None:
        for v in event_marks(truth["events"]):
            ax.axvline(v, color="0.45", lw=0.6, ls="--")
    if ev.get("pitchfork") is not None:
        ax.axvline(ev["pitchfork"], color=RC_EVENTS_BLUE, lw=0.6, ls=":")
    hopf = shown_hopf(d, truth)
    if hopf is None:  # the gain's reference: every crossing
        hopf_marks = ev.get("hopf") or []
    else:  # the RC: the crossings its figures show
        hopf_marks = sorted(set(hopf["C+"]) | set(hopf["C-"]))
    for v in hopf_marks:
        ax.axvline(v, color=RC_EVENTS_BLUE, lw=0.6, ls=":")
    chaos = shown_chaos(d)
    if chaos["at"] is not None:
        ax.axvline(chaos["at"], color=RC_EVENTS_BLUE, lw=0.6, ls=":")
    if shows_separatrix(d):
        for x0, x1 in ev.get("homoclinic") or []:
            ax.axvspan(x0, x1, color=RC_EVENTS_BLUE, alpha=0.18, lw=0)


def event_lines(d, truth, method, chars):
    """The legend entries of the events' marks (:func:`reference_lines`): the target's (dashed; along rho, read off its own run
    ``truth``) and the swept system's (dotted), each a line broken between its events where it would run past ``chars``
    characters."""
    from matplotlib.lines import Line2D

    lines = []
    if method == "line" and truth is not None:
        text = f"target: {events_text(truth['events'], True, run_grid(truth), shown_chaos(truth))}"
        lines.append(
            Line2D(
                [], [], color="0.45", lw=0.8, ls="--", label=paper.wrap(text, chars, ", ", length=paper.drawn_length)
            )
        )
    text = (
        f"{model_name(d)}: "
        f"{events_text(d['events'], shows_separatrix(d), run_grid(d), shown_chaos(d), shown_hopf(d, truth))}"
    )
    lines.append(
        Line2D(
            [], [], color=RC_EVENTS_BLUE, lw=0.8, ls=":", label=paper.wrap(text, chars, ", ", length=paper.drawn_length)
        )
    )
    return lines


def legend_prefix(d, truth):
    """What starts a legend entry of the diagram for the swept system: its name (the RC, or the gain's reference) where the target
    is laid under it, so that the two are told apart; nothing where it is drawn alone."""
    return f"{model_name(d)}: " if truth is not None else ""


def entry_of(label):
    """The legend entry of the diagram an attractor's maxima of ``label`` fall under, and its place among the entries: chaotic, a
    torus, the periods together (they share one colour), unresolved. A fixed point has its own marks (:func:`fixed_point_entries`)
    and a diverged point no maxima. (place, name)."""
    if label == "chaotic":
        return 0, "chaotic"
    elif label == "torus":
        return 1, "torus"
    elif str(label).startswith("period"):
        return 2, "period-k"
    elif label == "unresolved":
        return 3, "unresolved"
    else:
        raise ValueError(f"no legend entry for the maxima of the label {label!r}")


def label_entries(labels, truth, prefix):
    """The legend entries of the diagram for the attractors: one per label of the swept system drawn (:func:`entry_of`;
    ``prefix``, :func:`legend_prefix`, starts them), and the target. [(handle, text)]."""
    from matplotlib.lines import Line2D

    entries, shown = [], []
    for lab in sorted(labels, key=lambda v: entry_of(v)[0]):
        name = entry_of(lab)[1]
        if name not in shown:
            entries.append((Line2D([], [], ls="", marker="s", color=colour(lab), ms=6), f"{prefix}{name}"))
            shown.append(name)
    if truth is not None:
        entries.append((Line2D([], [], ls="", marker="o", color="0.72", ms=3.5, mew=0), "target"))
    return entries


def fixed_point_entries(drawn, prefix):
    """The legend entries of the diagram for the swept system's origin and C+- (``drawn``, the (kind, stable) of the marks drawn:
    :func:`draw_fixed_points`): one per kind, the origin first, its marks side by side -- stable then unstable, those drawn --
    and named in the same order; ``prefix`` (:func:`legend_prefix`) starts them. [(handle, text)]; a handle of two marks is a
    tuple, drawn by matplotlib's HandlerTuple."""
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


# the ordinate of the diagram: its top this many times the highest maximum it is scaled to, room for the legend above the
# attractors
HEADROOM = 1.25
# a fixed point higher than this many times that maximum does not set the top (it is marked there instead)
FAR_FIXED_POINT = 1.5
# the bottom at least this low, so that the marks at the origin (z = 0, or |x| = 0) stand clear of the axis
FLOOR = -2.0
BELOW_LOWEST = 1.0  # and at least this far below the lowest fixed point drawn
NO_SCALE = 1.0  # the height the top is scaled to when no attractor and no fixed point above the origin gives one
FAR_MARK_AT = 0.985  # the marks of what lies above the axis, at this share of the top (inside the panel)


def set_diagram_height(ax, d, truth, heights):
    """The range of the ordinate, from the maxima of the attractors that do not lie far above the rest (the RC's and the target's;
    plotting.lorenz.not_far) and from the RC's fixed points drawn (``heights``) that do not lie far above those; where every
    attractor of the sweep is a fixed point, from the heights of the fixed points drawn that do not lie far above the rest. A far
    attractor or fixed point is marked at the top edge instead (:func:`mark_far`). Returns the top."""
    sets = [
        values_of(q)
        for dd in (d, truth)
        if dd is not None
        for q in dd["maxima"]
        if values_of(q).size and q["label"] != "fixed point"
    ]
    if sets:
        near = [float(np.max(v)) for v in not_far(sets)]
        zmax = max(max(near), max([z for z in heights if z < FAR_FIXED_POINT * max(near)], default=NO_SCALE))
    else:  # no attractor but fixed points: the fixed points set the scale (the origin, at 0, does not)
        zmax = max([float(v[0]) for v in not_far([np.atleast_1d(z) for z in heights if z > 0.0])], default=NO_SCALE)
    ytop = HEADROOM * zmax
    ax.set_ylim(min(FLOOR, min(heights, default=0.0) - BELOW_LOWEST), ytop)
    return ytop


def mark_far(ax, d, grid, section, ytop, prefix):
    """A triangle at the top edge at every grid point where the RC's attractor or one of its C+- lies above the axis; ``prefix``
    starts its legend entry (:func:`legend_prefix`). Returns the entry, [(handle, text)] (none when nothing is above)."""
    saturation = saturation_limit(d)
    far = []
    for q in d["maxima"]:
        v = values_of(q)
        if v.size and float(np.max(v)) > ytop:
            far.append((q["x"], float(np.median(v))))
    far += [
        (x, height(r, section)) for x in grid for r, _ in c_pm(d["fps"], x, saturation) if height(r, section) > ytop
    ]
    if not far:
        return []
    fx = sorted({x for x, _ in far})
    fz = [z for _, z in far]
    (mark,) = ax.plot(fx, np.full(len(fx), FAR_MARK_AT * ytop), "^", color="k", ms=4)
    return [
        (
            mark,
            paper.wrap(f"{prefix}attracting set above the axis ({ORDINATE[section]} {min(fz):.0f}-{max(fz):.0f})", 20),
        )
    ]


def draw_diagram(ax, d, truth, method, grid, train_points):
    """The bifurcation diagram of a sweep (``d``; ``truth``, the target laid under it, or None): the target in grey under the
    RC's maxima by label, the RC's origin and C+-, the vertical marks of the training points and the events, the ordinate's
    range and name, what lies above it marked at the top. The sweep's axis is set first (:func:`sweep_scale`). Returns the
    legend's entries, [(handle, text)] (the events' lines apart: :func:`event_lines`); where the legend goes is the drawing's."""
    section = line_section(d)
    if truth is not None:
        draw_target(ax, truth, section)
    labels = draw_maxima(ax, d)
    heights, drawn = draw_fixed_points(ax, d, grid, section)
    reference_lines(ax, d, truth, method, train_points)
    prefix = legend_prefix(d, truth)
    ax.set_ylabel(f"{ORDINATE[section]} maxima")
    ytop = set_diagram_height(ax, d, truth, heights)
    entries = label_entries(labels, truth, prefix) + fixed_point_entries(drawn, prefix)
    return entries + mark_far(ax, d, grid, section, ytop, prefix)


# --------------------------------------------------------------------------------------------------- the Lyapunov exponents

# the exponents' axis, on its symlog scale: room below the lowest lambda_3 of the runs drawn (about -21) and above the highest
# lambda_1 (about 1.6)
EXPONENT_RANGE = (-40, 2.5)
# the swept system's exponents in the legend: the RC's told apart from the target's by a hat, as its parameter is; the gain's
# reference is a flow, as the target is
EXPONENT_SYMBOLS = {"line": "\\hat\\lambda", "gain": "\\hat\\lambda", "reference": "\\lambda"}  # by the run's method
# the exponents' legend: the legend box, its columns closer than the other legends' (a row's name, then its three exponents)
LEG_EXPONENTS = {**LEG, "columnspacing": 0.8}


def draw_exponents(ax, d, truth, method, train_points, **where):
    """The three Lyapunov exponents of the rank-1 attractor along the sweep: the RC's (markers) and the target's (grey lines,
    broken where the target rests on a fixed point), on a symlog axis; the same vertical marks as the diagram. Their legend in
    rows, the target's and the swept system's, each named in its first column; ``where`` (loc, bbox_to_anchor, fontsize, ...)
    passed on to it. Returns the legend and the exponents drawn, [rows of (x, exponent)] (where the legend may not go)."""
    from matplotlib.lines import Line2D

    reference_lines(ax, d, truth, method, train_points)
    targets, models, xy = [], [], []  # the legend's rows: the target's exponents, the RC's
    for j, (c, marker, line) in enumerate(LE_STYLE):
        if truth is not None:
            tl = target_exponent(truth["points"], j + 1)
            if np.isfinite(tl[:, 1]).any():
                targets += ax.plot(tl[:, 0], tl[:, 1], line, color="0.55", lw=1.0, label=f"$\\lambda_{j + 1}$")
                xy.append(tl)
        ml = model_exponent(d["points"], j + 1)
        if ml.size:
            name = f"${EXPONENT_SYMBOLS[d['snap']['config']['method']]}_{j + 1}$"
            models += ax.plot(ml[:, 0], ml[:, 1], marker, color=c, ms=1.8, mew=0.3, label=name)
            xy.append(ml)
    ax.set_yscale("symlog", linthresh=1.0, linscale=1.2)
    ax.set_ylim(*EXPONENT_RANGE)
    ax.set_yticks(LE_TICKS)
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
        **{**LEG_EXPONENTS, **where},
    )
    return legend, xy


# ------------------------------------------------------------------------------------------- the closed loop's eigenvalues

# the eigenvalues' panel reaches at least this far from 0 (the unit circle with a margin), and this far beyond the largest
# modulus drawn
UNIT_VIEW, EIGENVALUE_MARGIN = 1.12, 0.06


def unit_circle(ax):
    """The unit circle: a multiplier outside it is an unstable direction of the closed loop."""
    th = np.linspace(0.0, 2.0 * np.pi, 720)
    ax.plot(np.cos(th), np.sin(th), color="0.6", lw=0.6, label="unit circle")


def moving_eigenvalues(d):
    """The eigenvalues of the closed loop that move along the sweep (root_locus.csv): (the grid point of each, the eigenvalues)."""
    return np.array([q["x"] for q in d["locus"]]), np.array([complex(q["re"], q["im"]) for q in d["locus"]])


def eigenvalue_extent(moving):
    """How far from 0 the eigenvalues' panel reaches on each axis, to take in the unit circle and the eigenvalues ``moving`` (the
    unit circle alone where there are none)."""
    if not moving.size:
        return UNIT_VIEW
    return max(UNIT_VIEW, float(np.max(np.abs(moving))) + EIGENVALUE_MARGIN)


def eigenvalue_disc(ax, d):
    """For the baseline with a random input layer, which moves every eigenvalue of the closed loop: the disc of A_0 (its
    spectral radius), dashed. Nothing for an RC with the analytic input layer."""
    if not random_input_layer(d["snap"]):
        return
    radius = float(d["snap"]["reservoir"]["spectral_radius"])
    th = np.linspace(0.0, 2.0 * np.pi, 720)
    ax.plot(
        radius * np.cos(th),
        radius * np.sin(th),
        color="0.3",
        lw=0.6,
        ls="--",
        label=f"disc of $A_0$ ($|\\mu|$ = {radius:g})",
    )


def unshifted_eigenvalues(ax, d, width):
    """The eigenvalues of the closed loop that training leaves in place (spectrum.csv), grey: where A_0 has them; for the
    baseline with a random input layer, which moves every eigenvalue, the closed loop's eigenvalues inside the disc of A_0 at
    the training points' models. Named in the legend in lines of about ``width`` characters."""
    fixed = (
        np.array([complex(r["re"], r["im"]) for r in d["spectrum"] if not r["moved_by_training"]])
        if d["spectrum"]
        else np.zeros(0, complex)
    )
    if not fixed.size:
        return
    if random_input_layer(d["snap"]):
        name = "inside the disc ($W_{\\rm cl}$ at the training points)"
    else:
        name = "unshifted eigenvalues"
    ax.scatter(fixed.real, fixed.imag, s=2.5, color="0.4", linewidths=0, label=paper.wrap(name, width))
