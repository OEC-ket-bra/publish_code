"""The bifurcation planes of Fig. 2 from the committed metrics: the target's (a, c) plane and its corner at its Zero-Hopf point, and the
same two for the barycentric mixture of the triangle's three vertex models -- the RC's corner being the window where its own fold, the
Hopf curve of its inner fixed point and its own Zero-Hopf point lie (tracked by the ``rossler_fixed_points`` run). The chaotic points are
coloured by the kind of their first-return map (spiral / screw / funnel; banded, scattered or monotone as 'other') from the sections runs. The
target's panels carry the Hopf curve of its inner fixed point P2, its fold and its Zero-Hopf point (analytic; ``rossler_curves``); the
RC's panels carry only what is the RC's own: its tracked fold, Hopf curve (of its inner fixed point) and Zero-Hopf point, and the
triangle (its vertices -- the training parameter values -- emphasised). The curves are drawn alike on both (one style for the Hopf
curve, one for the fold). Nothing of the target is drawn on the RC. Without the corners (``--zh-truth none --zh-mixture none``, as for
the baseline with a random input layer) the figure has the two planes only.
    python scripts/plot_rossler_plane.py [--mixture rossler_full_observe/plane_mixture] [--name planes]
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
from plotting.files import OUTPUTS, figure_dir, read_csv, read_json, save_figure  # noqa: E402
from plotting.rossler import CHAOS_KINDS, COLOURS, ORDER  # noqa: E402

# ------------------------------------------------------------------------------------------------------------- the tables


def read_kinds(experiment):
    """(a, c) -> the kind of the first-return map of each chaotic point of a sections run, if it exists."""
    path = OUTPUTS / experiment / "metrics" / "sections.csv"
    if not path.exists():
        return {}
    return {(round(float(r["a"]), 6), round(float(r["c"]), 6)): r.get("kind") for r in read_csv(path)}


def read_tables(args):
    """Everything the figure draws, by the runs named on the command line: the planes present (truth, mixture, zh_truth,
    zh_mixture -- the RC's corner may be several runs on one regular grid), the kinds of the chaotic points of the two full
    planes, the curves, the RC's own tracked fixed points (or None), and the snapshot of the mixture's run."""
    planes = {
        k: read_csv(OUTPUTS / v / "metrics" / "plane.csv")
        for k, v in (("truth", args.truth), ("mixture", args.mixture), ("zh_truth", args.zh_truth))
        if (OUTPUTS / v / "metrics" / "plane.csv").exists()
    }
    zh_rows = [
        r
        for v in args.zh_mixture
        if (OUTPUTS / v / "metrics" / "plane.csv").exists()
        for r in read_csv(OUTPUTS / v / "metrics" / "plane.csv")
    ]
    if zh_rows:
        planes["zh_mixture"] = zh_rows
    own_path = OUTPUTS / args.zh_fixed_points / "metrics" / "events.json"
    snap = read_json(OUTPUTS / args.mixture / "metrics" / "config_snapshot.json")
    own = read_json(own_path) if own_path.exists() else None
    own_snap = read_json(own_path.parent / "config_snapshot.json") if own_path.exists() else None
    return {
        "planes": planes,
        "kinds": {"truth": read_kinds(args.sections_truth), "mixture": read_kinds(args.sections_mixture)},
        "curves": read_json(OUTPUTS / args.curves / "metrics" / "curves.json"),
        "own": own,
        # whether the tracked fixed points are those of the plane's own RC (the same reservoir, input layer and readout):
        # only then is its Zero-Hopf point marked on the plane
        "own_is_mixtures": own_snap is not None and own_snap["config"]["rc"] == snap["config"]["rc"],
        "snap": snap,
    }


# ---------------------------------------------------------------------------------------------------------------- a plane


def plane_label(label):
    """The entry of ORDER a label of plane.csv is drawn as: itself, period-8 for a longer period, unresolved for any other."""
    if label in ORDER:
        return label
    elif str(label).startswith("period"):
        return "period-8"
    else:  # a label the planes have no colour for
        return "unresolved"


def label_image(rows, kinds=None):
    """The plane's labels as an image on its regular grid: (a values, c values, index array into ORDER); a chaotic point takes the kind of
    its first-return map when ``kinds`` has one (banded, scattered or monotone: 'other')."""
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
            kd = kinds.get((round(float(r["a"]), 6), round(float(r["c"]), 6)))
            if kd is not None:
                lab = CHAOS_KINDS.get(kd, "chaotic: other")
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
        pts[:, 0], pts[:, 1], ls, color="w", lw=1.1, path_effects=[pe.withStroke(linewidth=2.6, foreground="k")], label=lab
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
    """The triangle of the three records, its vertices emphasised."""
    t = np.array(triangle)
    ax.plot(*np.vstack([t, t[:1]]).T, "-", color="k", lw=1.2)
    ax.plot(
        t[:, 0],
        t[:, 1],
        "o",
        color="w",
        mec="k",
        ms=7,
        mew=1.4,
        zorder=6,
        label="training parameter values",
    )


def draw_zero_hopf_star(ax, point):
    """The RC's Zero-Hopf point (tracked on its corner), a black star."""
    ax.plot(*point, "*", color="k", mec="w", ms=11, mew=0.9, zorder=5, clip_on=False, label="RC: Zero-Hopf point")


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
    ax.set_title(title, fontsize=8.5)
    return {int(v) for v in np.unique(img[np.isfinite(img)])}


# ------------------------------------------------------------------------------------------------------------- the figure


def draw_planes(axes, t, args, corners):
    """The planes present on their panels: the target's plane and corner above, the RC's below (side by side without the corners).
    Returns the indices into ORDER of the labels present on any of them."""
    planes, kinds, curves, own = t["planes"], t["kinds"], t["curves"], t["own"]
    random_layer = t["snap"].get("reservoir", {}).get("input_layer") == "random"
    present = set()
    if "truth" in planes:
        present |= draw_plane(axes[0, 0], planes["truth"], "(a) target", curves=curves, kinds=kinds["truth"])
    if "zh_truth" in planes:
        present |= draw_plane(
            axes[0, 1], planes["zh_truth"], "(b) target, near its Zero-Hopf point", curves=curves, zoom=True
        )
    if "mixture" in planes:
        present |= draw_plane(
            axes[1, 0],
            planes["mixture"],
            ("(b)" if not corners else "(c)")
            + " RC"
            + (" (random input layer)" if random_layer else "")
            + ": three training-point models mixed",
            triangle=t["snap"]["config"]["triangle"],
            kinds=kinds["mixture"],
            star=own.get("zero_hopf") if own and t["own_is_mixtures"] else None,
            hat=True,
        )
    if "zh_mixture" in planes:
        present |= draw_plane(
            axes[1, 1],
            planes["zh_mixture"],
            "(d) RC: its own fold, Hopf curve and Zero-Hopf point" if own else "(d) RC, enlarged",
            own=own,
            zoom=True,
            hat=True,
        )
    return present


def legend_order(labels):
    """The labels in ORDER's order, the periods among them in their natural order (period-1, period-2, period-3, ...)."""
    periods = iter(sorted((k for k in labels if k.startswith("period-")), key=lambda k: int(k.split("-")[1])))
    return [next(periods) if k.startswith("period-") else k for k in labels]


def figure_legend(fig, axes, present, corners):
    """The legend above the panels: the labels present, then the curves and marks of the panels (from (a) and the RC's), each
    once."""
    import matplotlib.pyplot as plt

    labels = legend_order([ORDER[i] for i in sorted(present)])
    patches = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[k]) for k in labels]
    handles, names = [], []
    for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
        if ax is None:
            continue
        for h, name in zip(*ax.get_legend_handles_labels()):
            if name not in names:
                handles.append(h)
                names.append(name)
    # above the panels' titles: hung from the top of the tall 2 x 2 figure; stacked on the titles of the short 1 x 2 one
    where = (
        dict(loc="upper center", bbox_to_anchor=(0.5, 1.01))
        if corners
        else dict(loc="lower center", bbox_to_anchor=(0.5, 0.93))
    )
    fig.legend(patches + handles, labels + names, ncol=6, frameon=False, fontsize=6.5, **where)


def main() -> int:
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
    ap.add_argument("--out", default="rossler_full_observe")
    ap.add_argument("--name", default="planes", help="the file name of the figure (without the extension)")
    ap.add_argument(
        "--out-file",
        default=None,
        help="write the figure to this path (without the extension) instead of figures/<group>/",
    )
    args = ap.parse_args()
    t = read_tables(args)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7}
    )
    corners = "zh_truth" in t["planes"] or "zh_mixture" in t["planes"]
    if corners:
        fig, axes = plt.subplots(
            2, 2, figsize=(7.2, 7.6), gridspec_kw={"width_ratios": [1.35, 1.0], "hspace": 0.32, "wspace": 0.28}
        )
    else:  # the two planes side by side
        fig, row = plt.subplots(1, 2, figsize=(7.2, 4.0), gridspec_kw={"wspace": 0.28})
        axes = np.array([[row[0], None], [row[1], None]], dtype=object)
    present = draw_planes(axes, t, args, corners)
    figure_legend(fig, axes, present, corners)
    saved = save_figure(fig, figure_dir(args.out) / args.name, args.out_file)
    plt.close(fig)
    print("saved", saved[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
