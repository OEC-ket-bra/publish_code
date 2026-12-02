"""The animated sweep of a run of the Lorenz route, one frame per grid point, from the committed metrics and the orbit tails in raw/
tails.npz: a run of ``lorenz_full`` (Fig. 1: the line, with the target laid under it, or the gain) or of ``lorenz_partial`` (Fig. 3:
the line of a loop that reads out x alone -- its orbits and the target's are drawn in delay coordinates (x(t), x(t - tau),
x(t - 2 tau)), the maxima are those of |x|, and the target is Fig. 1's). Frames at every ``--every``-th grid point; along the gain,
whose axis gives eps above 1 as much width as the longer stretch below it (as fig1_gain's does), the stretch below is thinned in
proportion, so that the cursor moves at one speed. Each frame is shown 60 ms (plotting.animation). The lower panels are the
figure's (a) and (b), drawn by the same code (plotting.lorenz_panels, as plot_lorenz_route.py draws them), with a cursor at the
frame's point and their legends right of them:
    top left     the orbits in (x, y, z) at the frame's point: the target's rank-1 attractor (grey; the line only) and the RC's
                 (coloured by its label), each an orbit, or a dot where its orbit comes to rest on a fixed point (as the table labels
                 it), the RC's label alone where it diverged; the RC's origin (a diamond) and C+- (dots), filled when stable, hollow
                 when not, as the figure draws them
    top middle   the first-return map of the maxima (z_n -> z_{n+1}, the Lorenz map; |x| for Fig. 3): the target grey, the RC
                 coloured, the diagonal; square, one range on both axes
    top right    the eigenvalues of the closed loop A + W_in W_out at the frame's point: those training leaves where A_0 has them
                 (grey, as in the figure's (c)), the unit circle, and the frame's shifted ones (enlarged, their moduli in the legend);
                 with a random input layer (which moves every eigenvalue) the disc of A_0, the closed loop at the training points
                 inside it (grey) and the frame's eigenvalues outside it (enlarged)
    middle       the bifurcation diagram along the sweep, as the figure's (a), and the cursor
    bottom       the three Lyapunov exponents along the sweep, as the figure's (b), and the cursor
    python scripts/gif_lorenz_route.py [--run lorenz_full_observe/line] [--truth lorenz_full_observe/truth] [--every 2]
        [--frames "24 30"] [--dpi 80]
        -> figures/<group>/<run>.gif, or one png per grid point of --frames (figures/<group>/<run>_<value>.png; a value off the
        grid is an error); a trial of a study over reservoirs, --run lorenz_full_observe/seeds/s01/line, ->
        figures/lorenz_full_observe/seeds_s01_line.gif. make_gifs.py draws the animations of every run that has one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting import space  # noqa: E402
from plotting.animation import write_frame, write_gif  # noqa: E402
from plotting.files import figure_dir, on_grid, random_input_layer  # noqa: E402
from plotting.lorenz import (  # noqa: E402
    GAIN_BREAK,
    GAIN_SHARE,
    ORDINATE,
    line_section,
    load,
    maxima_of,
    run_grid,
    sweep_axis,
    sweep_name,
    tails_of,
)
from plotting.lorenz_panels import (  # noqa: E402
    draw_diagram,
    draw_exponents,
    eigenvalue_disc,
    eigenvalue_extent,
    event_lines,
    moving_eigenvalues,
    rc_fixed_points,
    sweep_scale,
    unit_circle,
    unshifted_eigenvalues,
)
from plotting.style import LEG, colour, is_orbit  # noqa: E402

TAU = 5  # the delay, in samples, of the delay coordinates a loop that reads out x alone is drawn in
SIZE = (13.5, 10.6)  # inches: a frame
TOP_ROW_BOTTOM = 0.573  # the top row's lower edge, as a fraction of the frame's height
LOWER_RIGHT = 0.8  # the lower panels' right edge, as a fraction of the frame's width: their legends right of it
LEGEND_SIZE = 7.5  # points: the text of the lower panels' legends and of the orbits' legend
EVENTS_WIDTH = 42  # characters: a line of the events' legend entries, in the margin right of the diagram
SPECTRUM_WIDTH = 40  # characters: a line of the eigenvalues' legend
TARGET_GREY = "0.4"  # the target's attractor in the orbit panel
# the orbit panel's box where the run has no orbit stored to set it (every point diverged): about the Lorenz attractor's extent
NO_ORBIT_BOX = ((-25.0, 25.0), (-30.0, 30.0), (0.0, 70.0))
BOX_MARGIN = 1.0  # the orbit panel's box reaches this far beyond the orbits and the fixed points it holds
MAP_MARGIN = 1.0  # the return map's range reaches this far beyond the maxima it holds
FIXED_POINT_MS = 6.0  # the RC's origin and C+- in the orbit panel
# the frames by default: every other grid point of the line, every one of the gain's above eps = 1
LINE_EVERY, GAIN_EVERY = 2, 1


def delay(x):
    """An x series in delay coordinates: the columns x(t), x(t - TAU), x(t - 2 TAU)."""
    x = np.asarray(x, float).ravel()
    return np.column_stack([x[2 * TAU :], x[TAU:-TAU], x[: -2 * TAU]])


def point3(r):
    """A fixed point in the orbit panel: its (x, y, z), or (x, x, x) in delay coordinates."""
    r = np.atleast_1d(r).astype(float)
    return r if r.size == 3 else np.full(3, r[0])


def limits(tails):
    """The limits of the orbit panel's three axes, shared by every frame: from the 2nd and the 98th percentile of the orbits'
    extents (an orbit far outside them widens its own frame only)."""
    if not tails:
        return NO_ORBIT_BOX
    lo = np.array([t.min(axis=0) for t in tails])
    hi = np.array([t.max(axis=0) for t in tails])
    L = np.percentile(lo, 2, axis=0) - BOX_MARGIN
    H = np.percentile(hi, 98, axis=0) + BOX_MARGIN
    return (L[0], H[0]), (L[1], H[1]), (min(0.0, L[2]), H[2])


def widened(lims, points):
    """The limits ``lims`` widened to hold ``points`` (rows of (x, y, z)) as well, BOX_MARGIN beyond them."""
    if not len(points):
        return lims
    p = np.asarray(points, float)
    return tuple(
        (min(lo, float(p[:, k].min()) - BOX_MARGIN), max(hi, float(p[:, k].max()) + BOX_MARGIN))
        for k, (lo, hi) in enumerate(lims)
    )


def sweep_context(d, truth, run, truth_run):
    """What every frame of a run shares, read once: the grid and the sweep's axis, the title, the rows of the points, the orbits
    (in delay coordinates for a loop that reads out x alone), the maxima at every grid point, the limits of the orbit panel and
    of the eigenvalues' panel. ``truth`` is the target's tables, or None for a sweep the target is not laid under."""
    method = d["snap"]["config"]["method"]
    grid = run_grid(d)
    xlabel, train_points, marks = sweep_axis(d, method)
    rhos = [float(v) for v in d["snap"]["config"]["train_points"]]
    if method == "line":
        title = f"the line: the models of $\\rho$ = {rhos[0]:g} and {rhos[1]:g} mixed"
    elif method == "gain":
        title = f"the gain: the model of $\\rho$ = {rhos[0]:g} at feedback gain $\\varepsilon$"
    else:
        raise ValueError(f"unknown method {method!r}")
    if random_input_layer(d["snap"]):
        title = "baseline, random input layer; " + title
    tails = tails_of(run)
    truth_tails = tails_of(truth_run) if truth is not None else {}
    section = line_section(d)
    if section == "z":  # the loop reads out (x, y, z)
        axes3 = ("$x$", "$y$", "$z$")
    elif section == "x":  # a loop that reads out x alone: its orbits in delay coordinates, the target's from its x
        tails = {k: delay(t[:, 0]) for k, t in tails.items()}
        truth_tails = {k: delay(t[:, 0]) for k, t in truth_tails.items()}
        axes3 = ("$x(t)$", f"$x(t - {TAU}\\,\\Delta t)$", f"$x(t - {2 * TAU}\\,\\Delta t)$")
    else:
        raise ValueError(f"unknown section {section!r}")
    lims = limits([t for t in list(tails.values()) + list(truth_tails.values()) if np.all(np.isfinite(t))])
    # widened to hold the RC's fixed points drawn as well (where its attractors are fixed points, they may lie outside the orbits)
    lims = widened(lims, [point3(r) for x in grid for _, r, _ in rc_fixed_points(d, x)])
    return {
        "grid": grid,
        "method": method,
        "train_points": train_points,
        "marks": marks,
        "xlabel": xlabel,
        "var": sweep_name(method),
        "title": title,
        "points": {round(float(p["x"]), 6): p for p in d["points"]},
        "truth_labels": {round(float(p["x"]), 6): p["label"] for p in truth["points"]} if truth is not None else {},
        "tails": tails,
        "truth_tails": truth_tails,
        "axes3": axes3,
        "ordinate": ORDINATE[section],
        "max": maxima_of(d),
        "truth_max": maxima_of(truth) if truth is not None else {},
        "lims": lims,
        "R": eigenvalue_extent(moving_eigenvalues(d)[1]),
    }


# ---------------------------------------------------------------------------------------------------- the panels of a frame


def draw_attractor(ax, orbit, label, col, who, lw):
    """An attractor in the orbit panel in the colour ``col``, as its table labels it (``label``): an attractor that moves drawn as
    its orbit (``lw`` wide), one at rest on a fixed point as a dot where its orbit ends. Named in the legend by ``who`` and what
    is drawn."""
    if label == "fixed point":
        q = orbit[-1]
        ax.plot(
            [q[0]],
            [q[1]],
            [q[2]],
            "o",
            color=col,
            ms=8,
            label=f"{who}: fixed point at ({q[0]:.1f}, {q[1]:.1f}, {q[2]:.1f})",
        )
    elif is_orbit(label):
        ax.plot(orbit[:, 0], orbit[:, 1], orbit[:, 2], lw=lw, color=col, alpha=0.9, label=f"{who}: {label}")
    else:
        raise ValueError(f"no orbit is drawn for the label {label!r}")


def orbit_panel(ax, d, truth, p, ctx):
    """Top left: the attractors at the grid point ``p`` -- the target's (grey) and the RC's (coloured by its label), each an orbit
    or a dot where it comes to rest (:func:`draw_attractor`), the RC's label alone where it diverged -- and the RC's origin and
    C+- (plotting.lorenz_panels.rc_fixed_points, marked as plotting.space marks them). The legend names what is drawn."""
    x = float(p["x"])
    key = round(x, 6)
    lab = p["label"]
    xl, yl, zl = ctx["lims"]
    # the target's attractor where it has an orbit stored at this point (the line only: the gain has no target)
    if truth is not None and key in ctx["truth_tails"]:
        draw_attractor(ax, ctx["truth_tails"][key], ctx["truth_labels"][key], TARGET_GREY, "target", 0.45)
    tail = ctx["tails"].get(key)  # None where the run stored no orbit: it diverged there
    if lab == "diverged":  # no orbit to draw: its label alone
        ax.text2D(0.5, 0.5, "RC: diverged", transform=ax.transAxes, ha="center", fontsize=11, color="0.4")
    elif tail is None:
        raise SystemExit(f"no orbit of the RC at {x:g} in raw/tails.npz, which is labelled {lab!r}")
    elif lab == "fixed point" or is_orbit(lab):
        draw_attractor(ax, tail, lab, colour(lab), "RC", 0.55)
        if np.all(np.isfinite(tail)):  # an orbit outside the shared box widens this frame's
            xl, yl, zl = widened((xl, yl, zl), tail)
    else:
        raise ValueError(f"unknown label {lab!r}")
    present = [
        space.fixed_point(ax, point3(r), stable, kind, ms=FIXED_POINT_MS) for kind, r, stable in rc_fixed_points(d, x)
    ]
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_zlim(*zl)
    ax.view_init(*space.LORENZ_VIEW)
    ax.set_box_aspect((1.0, 1.0, 1.0), zoom=1.15)
    ax.set_xlabel(ctx["axes3"][0], labelpad=1)
    ax.set_ylabel(ctx["axes3"][1], labelpad=1)
    ax.set_zlabel(ctx["axes3"][2], labelpad=1)
    ax.tick_params(labelsize=7, pad=0)
    handles, names = ax.get_legend_handles_labels()
    marks = space.fixed_point_handles(present)  # the RC's fixed points drawn in this frame
    if handles or marks:  # (none where the RC diverged and nothing else is drawn)
        leg = ax.legend(
            handles + marks,
            names + [f"RC: {h.get_label()}" for h in marks],
            fontsize=LEGEND_SIZE,
            loc="upper left",
            bbox_to_anchor=(0.0, 1.0),
        )
        for h in leg.get_lines():
            h.set_linewidth(2.0)  # the orbits are drawn thin; their legend keys need not be
    target_label = ""
    if truth is not None:
        tp = ctx["truth_labels"].get(key)  # None where the target has no point here
        target_label = f"target: {tp if tp is not None else '-'};  "
    ax.set_title(f"{target_label}RC: {lab}", fontsize=10)


def return_map(ax, truth, p, ctx):
    """Top middle: the first-return map of the maxima at the grid point ``p`` (the Lorenz map), the target's (grey) and the RC's
    (coloured by its label), with the diagonal; a square panel with the same range on both axes."""
    key = round(float(p["x"]), 6)
    maps = []  # (label, maxima), colour, mark size, opacity, whose
    if truth is not None and key in ctx["truth_max"]:
        maps.append((ctx["truth_max"][key], "0.45", 3.0, 0.75, "target"))
    if key in ctx["max"]:
        maps.append((ctx["max"][key], colour(p["label"]), 2.4, 0.9, "RC"))
    allv = []
    for (label, v), cc, ms, alpha, who in maps:
        if label != "fixed point" and v.size > 2:  # a map needs a few maxima: an attractor at rest has none
            ax.plot(v[:-1], v[1:], ".", color=cc, ms=ms, alpha=alpha, label=who)
            allv.append(v)
    if allv:
        v = np.concatenate(allv)
        lo, hi = v.min() - MAP_MARGIN, v.max() + MAP_MARGIN
        ax.plot([lo, hi], [lo, hi], color="0.8", lw=0.6)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.legend(fontsize=8, loc="lower right")
    else:  # neither the target nor the RC oscillates here
        ax.text(
            0.5,
            0.5,
            "no oscillating attractor",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="0.45",
        )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"{ctx['ordinate']} maxima, $n$")
    ax.set_ylabel(f"{ctx['ordinate']} maxima, $n + 1$")
    ax.set_title(f"the Lorenz map of the {ctx['ordinate']} maxima", fontsize=9.5)


def eigenvalues(ax, d, p, ctx):
    """Top right: the eigenvalues of the closed loop at the grid point ``p`` -- the unit circle and those training leaves in place
    (grey; with a random input layer the disc of A_0 and the closed loop inside it at the training points), as the figure's (c)
    draws them (plotting.lorenz_panels), and this point's that training moves, enlarged, their moduli in the legend."""
    key = round(float(p["x"]), 6)
    me = np.array([complex(q["re"], q["im"]) for q in d["locus"] if round(float(q["x"]), 6) == key])
    unit_circle(ax)
    eigenvalue_disc(ax, d)
    unshifted_eigenvalues(ax, d, SPECTRUM_WIDTH)
    if me.size:  # named as in the figure's (c); the moduli, which move from frame to frame, added
        top = ", ".join(f"{abs(v):.3f}" for v in sorted(me, key=abs, reverse=True)[:3])
        more = ", ..." if me.size > 3 else ""
        if random_input_layer(d["snap"]):
            name = f"{me.size} outside the disc"
        else:
            name = f"{me.size} shifted eigenvalues"
        ax.scatter(
            me.real,
            me.imag,
            s=46,
            color="#1f77b4",
            edgecolors="k",
            linewidths=0.6,
            label=f"{name}: $|\\mu|$ = {top}{more}",
        )
    ax.set_aspect("equal")
    ax.set_xlim(-ctx["R"], ctx["R"])
    ax.set_ylim(-ctx["R"], ctx["R"])
    ax.set_xlabel("Re")
    ax.set_ylabel("Im")
    ax.set_title("eigenvalues of $A + W_{\\rm in} W_{\\rm out}$", fontsize=9.5)
    ax.legend(fontsize=7, loc="lower left")


# the lower panels' legends, right of them: their upper left corner at the panel's upper right, a little apart
RIGHT_OF_PANEL = {"loc": "upper left", "bbox_to_anchor": (1.01, 1.0), "fontsize": LEGEND_SIZE}


def diagram(ax, d, truth, ctx):
    """Middle: the bifurcation diagram along the whole sweep, as the figure's (a) (plotting.lorenz_panels.draw_diagram), the
    training points named above it; its legend, with the events' lines, right of it."""
    from matplotlib.legend_handler import HandlerTuple

    entries = draw_diagram(ax, d, truth, ctx["method"], ctx["grid"], ctx["train_points"])
    events = event_lines(d, truth, ctx["method"], EVENTS_WIDTH)
    ax.legend(
        [h for h, _ in entries] + events,
        [t for _, t in entries] + [h.get_label() for h in events],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        labelspacing=0.25,
        borderaxespad=0.0,
        **RIGHT_OF_PANEL,
        **LEG,
    )
    for v, mark in zip(ctx["train_points"], ctx["marks"]):
        ax.text(v, 1.0, mark, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)


def exponents(ax, d, truth, ctx):
    """Bottom: the three Lyapunov exponents along the whole sweep, as the figure's (b) (plotting.lorenz_panels.draw_exponents),
    their legend right of the panel -- none where no attractor of the sweep has exponents (every one a fixed point)."""
    legend, xy = draw_exponents(ax, d, truth, ctx["method"], ctx["train_points"], **RIGHT_OF_PANEL)
    if not xy:  # nothing drawn for the legend to name
        legend.remove()
    ax.set_xlabel(ctx["xlabel"])


def draw(d, truth, x, ctx):
    """The frame at the grid point ``x``: the three panels of that point above, the diagram and the exponents of the whole sweep
    below with the cursor at ``x``."""
    import matplotlib.pyplot as plt

    p = ctx["points"][round(float(x), 6)]
    fig = plt.figure(figsize=SIZE)
    top = fig.add_gridspec(
        1, 3, width_ratios=[1.6, 1.0, 1.0], wspace=0.42, left=0.05, right=0.98, top=0.93, bottom=TOP_ROW_BOTTOM
    )
    low = fig.add_gridspec(
        2, 1, height_ratios=[1.2, 1.0], hspace=0.08, left=0.06, right=LOWER_RIGHT, top=0.5, bottom=0.07
    )
    ax3 = fig.add_subplot(top[0], projection="3d")
    axr = fig.add_subplot(top[1])
    axc = fig.add_subplot(top[2])
    axa = fig.add_subplot(low[0])
    axb = fig.add_subplot(low[1], sharex=axa)
    sweep_scale(axa, ctx["method"], ctx["grid"])  # before the diagram thins its marks along it
    orbit_panel(ax3, d, truth, p, ctx)
    return_map(axr, truth, p, ctx)
    eigenvalues(axc, d, p, ctx)
    diagram(axa, d, truth, ctx)
    exponents(axb, d, truth, ctx)
    for ax in (axa, axb):
        ax.axvline(p["x"], color="k", lw=2.4, alpha=0.45)
    plt.setp(axa.get_xticklabels(), visible=False)
    fig.suptitle(f"{ctx['title']}: {ctx['var']} = {p['x']:g}", fontsize=11)
    return fig


# --------------------------------------------------------------------------------------------------------------- the files


def frame_points(ctx, every):
    """The grid points the animation shows, one frame each: every ``every``-th. Along the gain, whose axis gives eps above 1 the
    same share of the width as the longer stretch below it (gain_scale), the stretch below is thinned in proportion, so that the
    cursor moves at one speed across the axis."""
    grid = ctx["grid"]
    if ctx["method"] == "line":
        return grid[::every]
    elif ctx["method"] == "gain":
        below, above = grid[grid < GAIN_BREAK], grid[grid >= GAIN_BREAK]
        if not below.size or not above.size:  # the grid on one side of eps = 1 only: nothing to even out
            return grid[::every]
        thin = max(1, round((below.size / (1.0 - GAIN_SHARE)) / (above.size / GAIN_SHARE)))
        return np.concatenate([below[:: every * thin], above[::every]])
    else:
        raise ValueError(f"unknown method {ctx['method']!r}")


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lorenz_full_observe/line")
    ap.add_argument("--truth", default="lorenz_full_observe/truth")
    ap.add_argument(
        "--every",
        type=int,
        default=0,
        help=f"every n-th grid point (default: {LINE_EVERY} on the line, {GAIN_EVERY} on the gain, whose stretch below eps = 1 "
        "is thinned further)",
    )
    ap.add_argument(
        "--frames",
        default="",
        help="space-separated grid points: save those frames as png and no gif (each must be on the grid)",
    )
    ap.add_argument("--dpi", type=int, default=80)
    args = ap.parse_args()
    d = load(args.run)
    method = d["snap"]["config"]["method"]
    # the target runs along the line's axis and is laid under it, its maxima on the line's section; the gain has no target
    if method == "line":
        truth = load(args.truth, line_section(d))
    elif method == "gain":
        truth = None
    else:
        raise ValueError(f"unknown method {method!r}")
    ctx = sweep_context(d, truth, args.run, args.truth)
    group, name = args.run.split("/")[0], "_".join(args.run.split("/")[1:])
    out = figure_dir(group)  # named by the run (line, line_random, seeds_s01_line, ...)
    if args.frames:
        for v in args.frames.split():
            x = on_grid(ctx["grid"], float(v), "--frames")
            path = out / f"{name}_{x:g}.png"
            write_frame(draw(d, truth, x, ctx), path, args.dpi)
            print("saved", path)
    else:  # no frames named: the whole animation
        every = args.every or {"line": LINE_EVERY, "gain": GAIN_EVERY}[method]
        path = out / f"{name}.gif"
        n = write_gif((draw(d, truth, x, ctx) for x in frame_points(ctx, every)), path, args.dpi)
        print("saved", path, n, "frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
