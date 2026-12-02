"""The bifurcation planes of Fig. 2 from the committed metrics: the target's (a, c) plane and its corner at its Zero-Hopf point, and the
same two for the barycentric mixture of the triangle's three vertex models -- the RC's corner being the window where its own fold, the
Hopf curve of its inner fixed point and its own Zero-Hopf point lie (tracked by the ``rossler_fixed_points`` run). The chaotic points are
coloured by the kind of their first-return map (spiral / screw / funnel; banded, scattered or monotone as 'other', and so for now
a point whose sections run found no section or lost the orbit: plotting.rossler.CHAOS_KINDS) from the sections runs. The
target's panels carry the Hopf curve of its inner fixed point P2, its fold and its Zero-Hopf point (analytic; ``rossler_curves``); the
RC's panels carry only what is the RC's own: its tracked fold, Hopf curve (of its inner fixed point) and Zero-Hopf point, and the
training parameter values (the triangle's vertices, hollow). The curves are drawn alike on both (one style for the Hopf
curve, one for the fold). Nothing of the target is drawn on the RC. The paper's figure (:func:`layout`): the three planes in a
row, square -- the target's, the RC's with the anchoring input layer and the baseline's with a random input layer (``--random``) --, and under them,
smaller, the two corners and the first-return maps of the target and the RC laid over one another at two points of both planes
(``--return-maps``: a spiral and a screw attractor; marked on the target's plane and the RC's), their legend under them. Without
the baseline (``--random none``) the planes and their corners in 2 x 2; without the corners (``--zh-truth none --zh-mixture
none``) the two planes only. A run is left out by naming it 'none'; any other name must be a run with committed tables.
    python scripts/plot_rossler_plane.py [--mixture rossler_full_observe/plane_mixture] [--random none] [--name planes]
        ->  figures/rossler_full_observe/<name>.png and .pdf
    python scripts/plot_rossler_plane.py --mixture rossler_full_observe/plane_mixture_random --sections-mixture
        rossler_full_observe/sections_plane_mixture_random --zh-truth none --zh-mixture none --name planes_random
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting import paper, return_maps  # noqa: E402
from plotting.files import (  # noqa: E402
    NONE,
    OUTPUTS,
    figure_dir,
    random_input_layer,
    read_csv,
    read_json,
    save_figure,
    table_path,
)
from plotting.placement import below  # noqa: E402
from plotting.rossler import CHAOS_KINDS, COLOURS, ORDER  # noqa: E402

# ------------------------------------------------------------------------------------------------------------- the tables


def read_kinds(experiment):
    """(a, c) -> the kind of the first-return map of each chaotic point of a sections run ({} for 'none': no kinds)."""
    if experiment == NONE:
        return {}
    rows = read_csv(table_path(experiment, "sections.csv"))
    return {(round(float(r["a"]), 6), round(float(r["c"]), 6)): r["kind"] for r in rows}


def read_tables(args):
    """Everything the figure draws, by the runs named on the command line (one named 'none' is left out; any other must be
    there): the planes present (truth, mixture, zh_truth, zh_mixture -- the RC's corner may be several runs on one regular grid
    --, random), the kinds of the chaotic points of the full planes, the curves, the RC's own tracked fixed points (or None),
    and the snapshots of the mixture's and the random layer's runs."""
    planes = {
        "truth": read_csv(table_path(args.truth, "plane.csv")),
        "mixture": read_csv(table_path(args.mixture, "plane.csv")),
    }
    for k, v in (("zh_truth", args.zh_truth), ("random", args.random)):
        if v != NONE:
            planes[k] = read_csv(table_path(v, "plane.csv"))
    zh_rows = [r for v in args.zh_mixture if v != NONE for r in read_csv(table_path(v, "plane.csv"))]
    if zh_rows:
        planes["zh_mixture"] = zh_rows
    snap = read_json(table_path(args.mixture, "config_snapshot.json"))
    if args.zh_fixed_points == NONE:
        own, own_snap = None, None
    else:
        own = read_json(table_path(args.zh_fixed_points, "events.json"))
        own_snap = read_json(table_path(args.zh_fixed_points, "config_snapshot.json"))
    return {
        "planes": planes,
        "kinds": {
            "truth": read_kinds(args.sections_truth),
            "mixture": read_kinds(args.sections_mixture),
            "random": read_kinds(args.sections_random),
        },
        "random_snap": read_json(table_path(args.random, "config_snapshot.json")) if args.random != NONE else None,
        "curves": read_json(table_path(args.curves, "curves.json")),
        "own": own,
        # whether the tracked fixed points are those of the plane's own RC (the same reservoir, input layer and readout):
        # only then is its Zero-Hopf point marked on the plane
        "own_of_this_rc": own_snap is not None and own_snap["config"]["rc"] == snap["config"]["rc"],
        "snap": snap,
    }


# ---------------------------------------------------------------------------------------------------------------- a plane


def plane_label(label):
    """The entry of ORDER a label of plane.csv is drawn as: itself, period-8 for a longer period."""
    if label in ORDER:
        return label
    elif str(label).startswith("period"):
        return "period-8"
    else:
        raise ValueError(f"no colour for the label {label!r}")


def label_image(rows, kinds=None):
    """The plane's labels as an image on its regular grid: (a values, c values, index array into ORDER); a chaotic point takes the kind of
    its first-return map when ``kinds`` has one (plotting.rossler.CHAOS_KINDS: banded, scattered or monotone as 'other')."""
    a = np.array(sorted({float(r["a"]) for r in rows}))
    c = np.array(sorted({float(r["c"]) for r in rows}))
    for v in (a, c):  # several runs may be joined: they must form one regular grid
        if v.size >= 2 and not np.allclose(np.diff(v), v[1] - v[0], atol=1e-6):
            raise ValueError("the rows do not lie on one regular grid")
    ia = {round(v, 6): i for i, v in enumerate(a)}
    ic = {round(v, 6): i for i, v in enumerate(c)}
    img = np.full((c.size, a.size), np.nan)
    for r in rows:
        lab = plane_label(r["label"])
        if lab == "chaotic" and kinds:
            kd = kinds.get((round(float(r["a"]), 6), round(float(r["c"]), 6)))  # None: not a point of the sections run
            if kd is not None:
                if kd not in CHAOS_KINDS:
                    raise ValueError(f"unknown kind of return map {kd!r}")
                lab = CHAOS_KINDS[kd]
        img[ic[round(float(r["c"]), 6)], ia[round(float(r["a"]), 6)]] = ORDER.index(lab)
    return a, c, img


# the curves, drawn alike on the target's panels and the RC's: the Hopf curve of the inner fixed point (P2) and the fold of the two
CURVE_STYLE = {"hopf": ("-", "Hopf"), "fold": ("--", "fold")}


def draw_curve(ax, pts, kind):
    """One curve (``kind`` hopf or fold) through the points ``pts`` (a, c): white with a black edge, legible on every colour."""
    import matplotlib.patheffects as pe

    if kind not in CURVE_STYLE:
        raise ValueError(f"unknown curve {kind!r}")
    ls, lab = CURVE_STYLE[kind]
    ax.plot(
        pts[:, 0],
        pts[:, 1],
        ls,
        color="w",
        lw=1.1,
        path_effects=[pe.withStroke(linewidth=2.6, foreground="k")],
        label=lab,
    )


def draw_target_curves(ax, curves, zoom):
    """The target's own curves (analytic): the Hopf curve of its inner fixed point P2, the fold, the Zero-Hopf point. The Hopf curve
    of the outer fixed point P1 is not drawn: the RC's panels have no counterpart of it."""
    p = np.array(curves["hopf_P2"])
    if p.size:
        draw_curve(ax, p[np.argsort(p[:, 1])], "hopf")
    draw_curve(ax, np.array(curves["fold"]), "fold")
    ax.plot(
        *curves["zero_hopf"],
        "*",
        color="w",
        mec="k",
        ms=10 if zoom else 8,
        mew=0.8,
        zorder=5,
        label="target: Zero-Hopf point",
    )


def draw_own(ax, own):
    """The RC's own fixed points tracked on its corner: the Hopf curve of its inner fixed point, the fold of its two fixed points
    and its Zero-Hopf point."""
    cols = own["columns"]
    hopf = np.array([[e["a"], min(e["hopf"])] for e in cols if e["hopf"]])
    fold = np.array([[e["a"], e["fold"]] for e in cols if e["fold"] is not None])
    if hopf.size:
        draw_curve(ax, hopf, "hopf")
    if fold.size:
        draw_curve(ax, fold, "fold")
    if own.get("zero_hopf"):
        draw_zero_hopf_star(ax, own["zero_hopf"])


def draw_triangle(ax, triangle):
    """The three training parameter values (the triangle's vertices; its edges are not drawn), hollow: the label under them shows."""
    t = np.array(triangle)
    ax.plot(
        t[:, 0],
        t[:, 1],
        "o",
        color="k",
        mfc="none",
        mec="k",
        ms=7,
        mew=1.4,
        zorder=6,
        label="training\nparameter values",  # two lines: the legend no wider than the panels
    )


def draw_zero_hopf_star(ax, point):
    """The RC's Zero-Hopf point (tracked on its corner), a black star."""
    ax.plot(*point, "*", color="k", mec="w", ms=11, mew=0.9, zorder=5, clip_on=False, label="RC: Zero-Hopf point")


def mark_return_points(ax, points):
    """The points whose return maps are drawn, [(letter, a, c)]: a small hollow square, named by its panel's letter."""
    import matplotlib.patheffects as pe

    for letter, a, c in points:
        ax.plot(a, c, "s", mfc="none", mec="k", ms=6, mew=1.2, zorder=7)
        ax.annotate(
            letter,
            (a, c),
            xytext=(4, 3),
            textcoords="offset points",
            color="w",
            fontsize=paper.SMALL,
            path_effects=[pe.withStroke(linewidth=2.0, foreground="k")],
            zorder=7,
        )


TITLE_WIDTH = 28  # characters: a panel's title longer than this is broken after its comma


def draw_plane(ax, rows, title, curves=None, triangle=None, kinds=None, own=None, star=None, zoom=False, hat=False):
    """One plane: the labels, and ``curves`` (the target's; on the target's panels only) or ``triangle`` / ``own`` (the RC's: the
    training parameter values, the fixed points tracked on its corner -- its Hopf curve, fold and Zero-Hopf point);
    ``star``, the RC's Zero-Hopf point alone (on the RC's full plane). ``hat``: the axes are the RC's parameters (a-hat, c-hat, the
    values that set the weights of the three models), told apart from the target's (a, c). Returns the indices into ORDER of the
    labels present."""
    from matplotlib.colors import BoundaryNorm, ListedColormap

    a, c, img = label_image(rows, kinds)
    cmap = ListedColormap([COLOURS[k] for k in ORDER])
    norm = BoundaryNorm(np.arange(-0.5, len(ORDER)), cmap.N)
    da, dc = (a[1] - a[0]) / 2, (c[1] - c[0]) / 2
    ax.imshow(
        img,
        origin="lower",
        extent=(a[0] - da, a[-1] + da, c[0] - dc, c[-1] + dc),
        aspect="auto",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        rasterized=True,
    )
    if curves is not None:
        draw_target_curves(ax, curves, zoom)
    if own is not None:
        draw_own(ax, own)
    if star is not None:
        draw_zero_hopf_star(ax, star)
    if triangle is not None:
        draw_triangle(ax, triangle)
    ax.set_xlim(a[0] - da, a[-1] + da)
    ax.set_ylim(c[0] - dc, c[-1] + dc)
    ax.set_xlabel(r"$\hat a$" if hat else "$a$")
    ax.set_ylabel(r"$\hat c$" if hat else "$c$")
    ax.set_title(paper.wrap(title, TITLE_WIDTH, ", "))  # a long title broken after its comma, inside the panel's width
    return {int(v) for v in np.unique(img[np.isfinite(img)])}


# ------------------------------------------------------------------------------------------------------------- the figure


# the titles of the RC's planes, by its input layer (the paper's names): the anchoring input layer, and the baseline's random one
ANCHORED_RC = r"RC (anchoring $W_{\rm in}$)"
RANDOM_RC = r"RC (random $W_{\rm in}$)"


def draw_planes(panels, letters, t):
    """The planes present on their panels (``panels``: the plane's name -> its axes; a plane without a panel is not drawn), each
    titled by its letter (``letters``): the target's plane, the RC's (with the anchoring input layer; the baseline's when the run has a random
    input layer), the baseline's, and the two corners at the Zero-Hopf points (their letter alone). Returns the indices into ORDER
    of the labels present on any of them."""
    planes, kinds, curves, own = t["planes"], t["kinds"], t["curves"], t["own"]
    random_layer = random_input_layer(t["snap"])

    def drawn(name):
        return name in planes and name in panels

    def title(name, text):
        return f"({letters[name]})" + (f" {text}" if text else "")

    present = set()
    if drawn("truth"):
        present |= draw_plane(
            panels["truth"], planes["truth"], title("truth", "target"), curves=curves, kinds=kinds["truth"]
        )
    if drawn("mixture"):
        present |= draw_plane(
            panels["mixture"],
            planes["mixture"],
            title("mixture", RANDOM_RC if random_layer else ANCHORED_RC),
            triangle=t["snap"]["config"]["triangle"],
            kinds=kinds["mixture"],
            star=own.get("zero_hopf") if own and t["own_of_this_rc"] else None,
            hat=True,
        )
    if drawn("random"):  # the baseline's plane beside the RC's with the anchoring input layer
        present |= draw_plane(
            panels["random"],
            planes["random"],
            title("random", RANDOM_RC),
            triangle=t["random_snap"]["config"]["triangle"],
            kinds=kinds["random"],
            hat=True,
        )
    if drawn("zh_truth"):
        present |= draw_plane(panels["zh_truth"], planes["zh_truth"], title("zh_truth", ""), curves=curves, zoom=True)
    if drawn("zh_mixture"):
        present |= draw_plane(
            panels["zh_mixture"], planes["zh_mixture"], title("zh_mixture", ""), own=own, zoom=True, hat=True
        )
    return present


RETURN_MAPS = "spiral:0.23,4 screw:0.33,4"  # the points of the return maps, kind:a,c (both planes give them that kind)
# the target's map (grey dots) under the RC's (red crosses): told apart by the marker as well as the colour
RETURN_STYLES = {"target": ("0.45", "o"), "RC": ("#c0392b", "x")}


def return_points(text, letters):
    """The points of ``--return-maps`` ('kind:a,c ...'), each with its panel's letter: [(letter, kind, a, c)]."""
    points = []
    for letter, item in zip(letters, text.split()):
        kind, ac = item.split(":")
        a, c = (float(v) for v in ac.split(","))
        points.append((letter, kind, a, c))
    return points


def draw_return_maps(axes, points, args):
    """The first-return maps at ``points``, one panel each: the target's (sections of the target's plane) under the RC's (the
    sections of the RC's plane), titled by the kind the point was chosen for (the point itself is marked on the planes; a note
    is printed when a table gives it another kind). The panels side by side share the ordinate's name. Returns the legend's entries of the maps."""
    entries = []
    for k, (ax, (letter, kind, a, c)) in enumerate(zip(axes, points)):
        series = []
        for who, run in (("target", args.sections_truth), ("RC", args.sections_mixture)):
            minima, found = return_maps.sequence(OUTPUTS / run, a, c)
            if found != kind:
                print(f"note: the {who}'s map at ({a:g}, {c:g}) is {found}, not {kind}")
            series.append((minima, RETURN_STYLES[who], f"return map: {who}"))
        entries = return_maps.draw(ax, series)
        ax.set_title(f"({letter}) {kind}")
        ax.set_xlabel("$y_n$")  # the n-th local minimum of y
        ax.tick_params(labelsize=paper.SMALL)
        if k == 0:
            ax.set_ylabel("$y_{n+1}$", labelpad=0)
    return entries


def legend_order(labels):
    """The labels in ORDER's order, the periods among them in their natural order (period-1, period-2, period-3, ...)."""
    periods = iter(sorted((k for k in labels if k.startswith("period-")), key=lambda k: int(k.split("-")[1])))
    return [next(periods) if k.startswith("period-") else k for k in labels]


# the legend above the panels: smaller than the paper's other legends, the planes larger
LEGEND_COLUMNS, LEGEND_SIZE = 6, 9.5
# inches, by the panels: the three planes over the corners and the return maps, the planes over the corners (2 x 2), the two
# planes alone (1 x 2)
SIZES = {"full": (paper.WIDTH, 5.3), "corners": (paper.WIDTH, 6.6), "planes": (paper.WIDTH, 4.1)}
# the full figure: the planes' row and the row of the corners and the return maps, as shares of the height
ROWS = [1.3, 1.0]
WIDTHS = [1.7, 1.0]  # the 2 x 2 figure: the planes' column and the corners', as shares of the width


def layout(plt, t):
    """The figure and its panels, by what the tables hold. With the corners and the baseline: the three planes in a row, square
    (the target's, the RC's with the anchoring input layer, the baseline's), and under them, smaller and square, the two corners and the two return
    maps. With the corners alone: the target's plane and corner above the RC's. Without them: the two planes side by side.
    Returns (the figure, plane -> axes, plane -> letter, the return maps' axes)."""
    planes = t["planes"]
    corners = "zh_truth" in planes or "zh_mixture" in planes
    if corners and "random" in planes:
        fig = plt.figure(figsize=SIZES["full"], layout="constrained")
        outer = fig.add_gridspec(2, 1, height_ratios=ROWS)
        top, bottom = outer[0].subgridspec(1, 3), outer[1].subgridspec(1, 4)
        names = ("truth", "mixture", "random")
        panels = {name: fig.add_subplot(top[k]) for k, name in enumerate(names)}
        panels.update({name: fig.add_subplot(bottom[k]) for k, name in enumerate(("zh_truth", "zh_mixture"))})
        maps = [fig.add_subplot(bottom[k]) for k in (2, 3)]
        for ax in [*panels.values(), *maps]:
            ax.set_box_aspect(1.0)
        letters = {"truth": "a", "mixture": "b", "random": "c", "zh_truth": "d", "zh_mixture": "e"}
        return fig, panels, letters, maps
    elif corners:
        fig, axes = plt.subplots(
            2, 2, figsize=SIZES["corners"], layout="constrained", gridspec_kw={"width_ratios": WIDTHS}
        )
        panels = {"truth": axes[0, 0], "zh_truth": axes[0, 1], "mixture": axes[1, 0], "zh_mixture": axes[1, 1]}
        return fig, panels, {"truth": "a", "zh_truth": "b", "mixture": "c", "zh_mixture": "d"}, []
    else:  # the two planes side by side
        fig, row = plt.subplots(1, 2, figsize=SIZES["planes"], layout="constrained")
        return fig, {"truth": row[0], "mixture": row[1]}, {"truth": "a", "mixture": "b"}, []


SMALL_TICKS = 2  # at most this many intervals between the ticks of a small panel (a corner, a return map)


def small_panels(corners, maps):
    """The small square panels of the lower row: smaller numbers on all of them, and fewer of them on the corners (the return
    maps keep their own ticks, the same on both axes)."""
    from matplotlib.ticker import MaxNLocator

    for ax in [*corners, *maps]:
        ax.tick_params(labelsize=paper.SMALL)
    for ax in corners:
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=SMALL_TICKS, steps=[1, 2, 5, 10]))


def share_ordinate(first, others):
    """Panels side by side on one grid (the same range of c as ``first``): their ordinate's numbers on ``first`` alone, its name
    on a panel only where it differs from its left neighbour's (c of the target, c-hat of the RCs)."""
    left = first
    for ax in others:
        if ax.get_ylim() != first.get_ylim():  # another grid: the panel keeps its numbers
            left = ax
            continue
        ax.tick_params(labelleft=False)
        if ax.get_ylabel() == left.get_ylabel():
            ax.set_ylabel("")
        left = ax


def figure_legend(fig, panels, present, apart=()):
    """The legend above the panels: the labels present, then the curves and marks of the planes and the corners, each once, but
    those named in ``apart`` (put in a legend of their own under the corners)."""
    import matplotlib.pyplot as plt

    labels = legend_order([ORDER[i] for i in sorted(present)])
    patches = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[k]) for k in labels]
    handles, names = [], []
    for ax in panels.values():
        for h, name in zip(*ax.get_legend_handles_labels()):
            if name not in names and name not in apart:
                handles.append(h)
                names.append(name)
    # above the panels' titles, the layout making room for it; no wider than the panels
    fig.legend(
        patches + handles,
        labels + names,
        ncol=LEGEND_COLUMNS,
        fontsize=LEGEND_SIZE,
        frameon=False,
        loc="outside upper center",
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=0.6,
        markerscale=1.4,
    )


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="rossler_full_observe/plane_truth")
    ap.add_argument("--mixture", default="rossler_full_observe/plane_mixture")
    ap.add_argument("--zh-truth", default="rossler_full_observe/zh_truth")
    ap.add_argument(
        "--zh-mixture",
        nargs="+",
        default=["rossler_full_observe/zh_rc"],
        help="the RC's corner, as one run or several on one regular grid",
    )
    ap.add_argument(
        "--zh-fixed-points",
        default="rossler_full_observe/zh_rc_fixed_points",
        help="the RC's own fixed points tracked on that corner (its Hopf curve, fold and Zero-Hopf point)",
    )
    ap.add_argument("--curves", default="rossler_full_observe/bifurcation_curves")
    ap.add_argument("--sections-truth", default="rossler_full_observe/sections_plane_truth")
    ap.add_argument("--sections-mixture", default="rossler_full_observe/sections_plane_mixture")
    ap.add_argument(
        "--random",
        default="rossler_full_observe/plane_mixture_random",
        help="the baseline's plane (a random input layer), the third of the row of planes when the corners are drawn ('none': "
        "the planes and the corners in 2 x 2)",
    )
    ap.add_argument("--sections-random", default="rossler_full_observe/sections_plane_mixture_random")
    ap.add_argument("--return-maps", default=RETURN_MAPS, help="the points of the return maps beside it, kind:a,c ...")
    ap.add_argument("--out", default="rossler_full_observe")
    ap.add_argument("--name", default="planes", help="the file name of the figure (without the extension)")
    ap.add_argument(
        "--out-file",
        default=None,
        help="write the figure to this path (without the extension) instead of figures/<group>/",
    )
    args = ap.parse_args()
    t = read_tables(args)
    paper.use(plt)
    fig, panels, letters, maps = layout(plt, t)
    present = draw_planes(panels, letters, t)
    entries = []
    if maps:  # the return maps, their points marked on the target's plane and the RC's
        points = return_points(args.return_maps, "fg")
        entries = draw_return_maps(maps, points, args)
        for name in ("truth", "mixture"):
            mark_return_points(panels[name], [(letter, a, c) for letter, _, a, c in points])
        small_panels([panels["zh_truth"], panels["zh_mixture"]], maps)
    if "random" in panels:  # the three planes side by side share the ordinate (one grid): its numbers on the first only
        share_ordinate(panels["truth"], [panels["mixture"], panels["random"]])
    corners = [panels["zh_truth"], panels["zh_mixture"]] if maps else []
    corner_entries = {}  # the full figure: the curves and the Zero-Hopf points in a legend under the corners
    for ax in corners:
        for h, name in zip(*ax.get_legend_handles_labels()):
            corner_entries.setdefault(name, h)
    figure_legend(fig, panels, present, apart=set(corner_entries))
    if corner_entries:  # under the corners, the layout settled first
        below(
            fig,
            list(corner_entries.values()),
            list(corner_entries),
            panels=corners,
            ncol=2,
            fontsize=LEGEND_SIZE,
            frameon=False,
            handlelength=1.6,
            handletextpad=0.4,
            columnspacing=0.8,
        )
    if entries:  # the return maps' legend under them, the layout settled first
        below(
            fig,
            [h for h, _ in entries],
            [n for _, n in entries],
            panels=maps,
            ncol=len(entries),
            fontsize=LEGEND_SIZE,
            frameon=False,
            handletextpad=0.2,
            columnspacing=0.8,
        )
    saved = save_figure(fig, figure_dir(args.out) / args.name, args.out_file)
    plt.close(fig)
    print("saved", saved[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
