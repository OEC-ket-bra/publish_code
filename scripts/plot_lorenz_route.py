"""The Lorenz route from the committed metrics of the ``lorenz_full`` runs (Fig. 1) or of the ``lorenz_partial`` runs (Fig. 3: the
loop reads out x alone, the ordinate of the bifurcation diagram is then the maxima of |x| and a fixed point is drawn at its |x|), one
figure per method:
the line (the models of two record sets mixed along rho-hat, the RC's rho; the target laid under it at rho = rho-hat) -> fig1_line, and the gain (the model of one record
set at gain eps) -> fig1_gain. With ``--orbits``, the line's figure opens with a row of panels in (x, y, z), all in one box:
the records at each training point (the target's equilibria on them) and the RC's rank-1 attractor at each rho of ``--orbits`` (raw/
tails.npz; the RC's origin and C+- on it), those rho marked above the diagram. Then four panels (the first two drawn by
plotting.lorenz_panels, as the animation gif_lorenz_route.py draws them):
    (a) the bifurcation diagram: z maxima of the rank-1 attractor (colour = label), the target's (grey:
        the attractor's maxima, or z of its stable origin or C+- below the chaos), the RC's origin (diamonds), C+ and C- (dots)
        at their z (filled = stable, hollow = unstable; its other fixed points are not drawn),
        the training points (black lines), the target's pitchfork, homoclinic explosion, chaotic attractor and Hopf (dashed), the
        RC's (dotted; its chaotic attractor where chaos is first found going up in Fig. 1, where the chaos at the lower training
        point ends going down in Fig. 3, plotting.lorenz.CHAOS_SHOWN; its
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
order, (a) the first of the row in (x, y, z) when there is one. A run is left out by naming it 'none'; any other name must be a
run with committed tables.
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
from plotting.files import NONE, OUTPUTS, figure_dir, on_grid, random_input_layer, read_csv, save_figure  # noqa: E402
from plotting.lorenz import (  # noqa: E402
    RHO_HAT,
    events_text,
    line_section,
    load,
    model_name,
    run_grid,
    shown_chaos,
    shown_hopf,
    shows_separatrix,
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
from plotting.placement import data_points, emptiest  # noqa: E402
from plotting.style import LEG, band_legend, colour, label_band  # noqa: E402

# --------------------------------------------------------------------------------------------- (a) the bifurcation diagram


def diagram(ax, d, truth, method, grid, train_points, marks, tag):
    """(a) the bifurcation diagram of a sweep (plotting.lorenz_panels.draw_diagram): the target (``truth``, or None) under the RC,
    the RC's C+-, the marks of the events (their legend, too long for (a), under the figure: :func:`figure_legends`), the
    training points named above the axis. ``tag`` is the panel's letter."""
    from matplotlib.legend_handler import HandlerTuple

    entries = draw_diagram(ax, d, truth, method, grid, train_points)
    panel_letter(ax, tag)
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
    # where the data leave room, as high as can be
    emptiest(ax, legend, data_points(ax), avoid=[LETTER_BOX], prefer="top")
    for v, mark in zip(train_points, marks):
        ax.text(v, 1.0, mark, transform=ax.get_xaxis_transform(), ha="center", va="bottom")


LETTER_BOX = (0.0, 0.7, 0.07, 1.0)  # where a panel's letter is, in the panel's fractions: no legend there


def panel_letter(ax, tag, x=0.008):
    """The panel's letter ``tag`` in its upper left corner."""
    ax.text(x, 0.97, f"({tag})", transform=ax.transAxes, va="top")


# ------------------------------------------------------------------------- (b) the Lyapunov exponents, and the bands under it


def exponents(ax, d, truth, method, train_points, tag):
    """(b) the three Lyapunov exponents of the rank-1 attractor along the sweep (plotting.lorenz_panels.draw_exponents): the
    RC's (markers) and the target's (grey lines, broken where the target rests on a fixed point), on a symlog axis; the same
    vertical marks as (a); the legend where the exponents leave room. ``tag`` is the panel's letter."""
    legend, xy = draw_exponents(ax, d, truth, method, train_points)
    panel_letter(ax, tag)
    if xy:  # where the exponents leave room
        emptiest(ax, legend, np.vstack(xy), avoid=[LETTER_BOX])


def bands(ax, d, truth, train_points, xlabel):
    """The bands under (b): the rank-1 label at every grid point, the target's (above) and the RC's (below), a fixed point painted
    by its name -- so that the diverged and unresolved points, which have no mark in (a), are seen too. Their legend under the
    axis' name, and under it the legend of the events' marks (plotting.lorenz_panels.event_lines), which is too long for (a)."""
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


# points between the axis' name and the legends under it, besides the tick labels and the name themselves
LEGEND_GAP = 12.0


def figure_legends(ax, keys, events):
    """Under the axis' name of ``ax``, the lowest panel on the sweep's axis, centred on the figure (so that a wide legend stays
    inside its width): the legend of the bands' colour classes ``keys`` (when the figure has bands) in one row, or in two where
    one row would be wider than the figure, and under it the events' lines ``events``, one per row."""
    from matplotlib.transforms import blended_transform_factory, offset_copy

    fig = ax.get_figure()
    drop = -(paper.TICK + paper.TEXT + LEGEND_GAP)  # points: the tick labels and the axis' name above the legend
    under = blended_transform_factory(fig.transFigure, offset_copy(ax.transAxes, fig, y=drop, units="points"))
    if not keys:  # a legend of the figure: the axes keep their own
        fig.legend(handles=events, loc="upper center", bbox_to_anchor=(0.5, 0.0), bbox_transform=under, ncol=1, **LEG)
        return
    where = dict(loc="upper center", bbox_to_anchor=(0.5, 0.0), bbox_transform=under)
    first = band_legend(ax, keys, ncol=len(keys), **where, **LEG)
    fig.canvas.draw()  # how wide one row is, and where the first legend is, to put the second under it
    if first.get_window_extent().width > fig.bbox.width:  # two rows (the axes' legend replaced)
        first = band_legend(ax, keys, ncol=-(-len(keys) // 2), **where, **LEG)
        fig.canvas.draw()
    box = first.get_window_extent().transformed(fig.transFigure.inverted())
    fig.legend(handles=events, loc="upper center", bbox_to_anchor=(0.5, box.y0), ncol=1, **LEG)


# ---------------------------------------------------------- (c) the closed loop's spectrum along the sweep, (d) the root locus


def sweep_colours(grid):
    """The colour map of the sweep variable, shared by (c), (d) and the colour bar: (colour map, normalisation)."""
    import matplotlib.pyplot as plt

    return plt.get_cmap("viridis"), plt.Normalize(grid.min(), grid.max())


SPECTRUM_WIDTH = 22  # the legend entries of (c) are broken at about this many characters


def spectrum(ax, d, grid, tag):
    """(c) the eigenvalues of the closed loop along the sweep: those training leaves where A_0 has them (grey) and those it moves
    (colour = the sweep variable). With a random input layer, which moves every eigenvalue: the disc of A_0 (dashed), the closed
    loop's eigenvalues inside it at the training points' models (grey), and those outside it at every point (colour). ``tag`` is
    the panel's letter."""
    cmap, norm = sweep_colours(grid)
    lx, le = moving_eigenvalues(d)
    unit_circle(ax)
    eigenvalue_disc(ax, d)
    unshifted_eigenvalues(ax, d, SPECTRUM_WIDTH)
    n_moved = int(round(le.size / max(np.unique(lx).size, 1)))  # the eigenvalues training moves, at each grid point
    if random_input_layer(d["snap"]):
        moved = "outside the disc"
    else:
        moved = f"{n_moved} shifted eigenvalues"
    ax.scatter(le.real, le.imag, c=cmap(norm(lx)), s=4, linewidths=0, label=paper.wrap(moved, SPECTRUM_WIDTH))
    R = eigenvalue_extent(le)
    ax.set_aspect("equal")
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_xlabel("Re", labelpad=1)
    ax.set_ylabel("Im", labelpad=0)
    # at the bottom left corner itself, clear of the eigenvalues on the real axis; the shifted ones before the others
    handles, names = ax.get_legend_handles_labels()
    order = [0, len(handles) - 1] + list(range(1, len(handles) - 1))  # the unit circle, the shifted, the rest as drawn
    ax.legend(
        [handles[k] for k in order],
        [names[k] for k in order],
        loc="lower left",
        markerscale=2.0,
        labelspacing=0.25,
        borderaxespad=0.0,
        **LEG,
    )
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

SPACE_ZOOM = 1.2  # the box of a panel in (x, y, z), this many times matplotlib's size in its cell
SPACE_TITLE_PAD = -4.0  # points: a panel's title drawn down onto the box's empty top corner


def space_row(fig, spec, d, run, orbits, grid, tags):
    """The row of panels in (x, y, z), in one box: the records at each training point, then the RC's rank-1 attractor at each rho
    of ``orbits`` with the RC's origin and C+-. Returns [(rho, letter)] of the attractors' panels, to mark them on the diagram."""
    rows = read_csv(OUTPUTS / run / "metrics" / "records.csv")
    beta = float(d["snap"]["config"]["data"]["beta"])
    train_points = [float(v) for v in d["snap"]["config"]["train_points"]]
    tails = tails_of(run)
    records = {rho: space.records_at(rows, rho) for rho in train_points}
    attractors = {}
    for rho in orbits:
        x = on_grid(grid, rho, "--orbits")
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
        space.set_box(ax, box, *space.LORENZ_VIEW, zoom=SPACE_ZOOM, zlabel=not attractors and j == len(records) - 1)
        ax.set_title(f"({next(tags)}) training, $\\rho$ = {rho:g}", pad=SPACE_TITLE_PAD)
    for j, (x, U) in enumerate(attractors.items()):
        ax = fig.add_subplot(cells[len(records) + j], projection="3d")
        space.draw_orbit(ax, U, colour("chaotic"))
        present += [space.fixed_point(ax, r, stable, kind) for kind, r, stable in rc_fixed_points(d, x)]
        space.set_box(ax, box, *space.LORENZ_VIEW, zoom=SPACE_ZOOM, zlabel=j == len(attractors) - 1)
        tag = next(tags)
        ax.set_title(f"({tag}) RC, {RHO_HAT} = {x:g}", pad=SPACE_TITLE_PAD)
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
HEIGHTS = {"space": 1.8, "diagram": 1.75, "exponents": 1.1, "bands": 0.4, "spectra": 2.45}
# the gaps under them: under the row (the marks above (a)), between two panels on one axis, under an axis' name, and under the
# axis' name and the legends there (the events', and the bands' above it) when the spectra follow
GAPS = {"space": 0.6, "shared": 0.07, "axis": 0.62, "events": 1.05, "bands": 1.65}
LEFT, RIGHT = 0.15, 0.99  # the panels' edges, as fractions of the figure's width (the axes' names to the left)
# a legend line of a run's events is broken between its events at about this many characters an inch
EVENTS_PER_INCH = 80 / 7.0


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


def draw(d, truth, method, run, args):
    """The figure of one sweep (``d``, a line or a gain, read from outputs/``run``; ``truth``, the target laid under a line, or
    None): the row in (x, y, z) above a line when ``args.orbits`` are given, (a) and (b) on the sweep's axis, the bands under
    them for a line, (c) and (d) below unless ``args.no_spectra``."""
    import matplotlib.pyplot as plt

    xlabel, train_points, marks = sweep_axis(d, method)
    grid = run_grid(d)
    has_bands = method == "line"  # the line's figure carries the bands of the rank-1 label, the target's above the RC's
    has_space = method == "line" and len(args.orbits) > 0  # the gain's figure has no row in (x, y, z)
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
    orbit_marks = space_row(fig, cell("space", 0.025, 0.95), d, run, args.orbits, grid, tags) if has_space else []
    axa = fig.add_subplot(cell("diagram"))
    axb = fig.add_subplot(cell("exponents"), sharex=axa)
    axl = fig.add_subplot(cell("bands"), sharex=axa) if has_bands else None
    sweep_scale(axa, method, grid)  # before (a) thins its marks along it and (b) places its legend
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
    # the last: put where the panels are
    figure_legends(axl if has_bands else axb, keys, event_lines(d, truth, method, round(EVENTS_PER_INCH * args.width)))
    return fig


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--line", default="lorenz_full_observe/line", help="the line's run ('none': no line's figure)")
    ap.add_argument("--gain", default="lorenz_full_observe/gain", help="the gain's run ('none': no gain's figure)")
    ap.add_argument("--truth", default="lorenz_full_observe/truth")
    ap.add_argument(
        "--reference",
        default=NONE,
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
    ap.add_argument("--no-spectra", action="store_true", help="leave out (c) and (d), the closed loop's eigenvalues")
    ap.add_argument("--width", type=float, default=paper.WIDTH, help="inches (the heights of the parts: HEIGHTS)")
    ap.add_argument(
        "--out-file",
        default=None,
        help="write the figure to this path (without the extension) instead of figures/<out>/",
    )
    args = ap.parse_args()
    paper.use(plt)
    out = figure_dir(args.out)
    # a run named 'none' is left out; any other must be there (load stops on a missing one), and is read once
    named = (("line", args.line), ("gain", args.gain), ("reference", args.reference))
    runs = [(method, run, load(run)) for method, run in named if run != NONE]
    if args.out_file and len(runs) != 1:
        raise SystemExit("--out-file names one figure: draw one run (the other 'none')")
    for method, run, d in runs:
        if method == "line":  # the target runs along rho too: laid under the line, its maxima on the line's section
            under = load(args.truth, line_section(d))
        elif method in ("gain", "reference"):  # no target along eps
            under = None
        else:
            raise ValueError(f"unknown method {method!r}")
        fig = draw(d, under, method, run, args)
        z_names = [a.zaxis.label for a in fig.axes if hasattr(a, "zaxis")]  # the tight box leaves out a 3D axis's name
        saved = save_figure(fig, out / f"{args.prefix}_{Path(run).name}", args.out_file, extra_artists=z_names)
        plt.close(fig)
        shown = events_text(d["events"], shows_separatrix(d), run_grid(d), shown_chaos(d), shown_hopf(d, under))
        print("saved", saved[0], f"| {model_name(d)}:", shown.replace("–", "-"))  # any console
    return 0


if __name__ == "__main__":
    sys.exit(main())
