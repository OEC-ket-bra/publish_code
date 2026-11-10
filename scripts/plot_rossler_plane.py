"""The bifurcation planes of Fig. 2 from the committed metrics: the target's (a, c) plane and its corner at its Zero-Hopf point, and the
same two for the barycentric mixture of the triangle's three vertex models -- the RC's corner being the window where its own fold, the
Hopf curve of its inner fixed point and its own Zero-Hopf point lie (tracked by the ``rossler_fixed_points`` run). The chaotic points are
coloured by the kind of their first-return map (spiral / screw / funnel; banded, scattered or monotone as 'other') from the sections runs. The
target's panels carry its Hopf curves of P2 and P1, its fold and its Zero-Hopf point (analytic; ``rossler_curves``); the RC's panels
carry only what is the RC's own: the Hopf crossings of P2 in the mixture's census, its tracked fold, Hopf curve and Zero-Hopf point, and
the triangle (its vertices -- the three records -- emphasised). Nothing of the target is drawn on the RC. Without the corners (``--zh-truth
none --zh-mixture none``, as for the control with a random input layer) the figure has the two planes only.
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
from plot_style import OUTPUTS, figure_dir, read_csv, read_json  # noqa: E402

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


def read_kinds(experiment):
    """(a, c) -> the kind of the first-return map (Barrio's section) of each chaotic / unresolved point of a sections run, if it exists."""
    path = OUTPUTS / experiment / "metrics" / "sections.csv"
    if not path.exists():
        return {}
    return {(round(float(r["a"]), 6), round(float(r["c"]), 6)): r.get("kind") for r in read_csv(path)}


def label_image(rows, kinds=None):
    """The plane's labels as an image on its regular grid: (a values, c values, index array into ORDER); a chaotic point takes the kind of
    its first-return map when ``kinds`` has one (banded, scattered or monotone: 'other')."""
    a = np.array(sorted({float(r["a"]) for r in rows}))
    c = np.array(sorted({float(r["c"]) for r in rows}))
    for v in (a, c):  # several runs may be joined: they must form one regular grid
        assert v.size < 2 or np.allclose(np.diff(v), v[1] - v[0], atol=1e-6), "the rows do not lie on one regular grid"
    ia = {round(v, 6): i for i, v in enumerate(a)}
    ic = {round(v, 6): i for i, v in enumerate(c)}
    img = np.full((c.size, a.size), np.nan)
    for r in rows:
        lab = (
            r["label"]
            if r["label"] in ORDER
            else ("period-8" if str(r["label"]).startswith("period") else "unresolved")
        )
        if lab == "chaotic" and kinds:
            kd = kinds.get((round(float(r["a"]), 6), round(float(r["c"]), 6)))
            if kd is not None:
                lab = CHAOS_KINDS.get(kd, "chaotic: other")
        img[ic[round(float(r["c"]), 6)], ia[round(float(r["a"]), 6)]] = ORDER.index(lab)
    return a, c, img


def draw_plane(ax, rows, title, curves=None, census=None, triangle=None, kinds=None, own=None, zoom=False):
    """One plane: the labels, and ``curves`` (the target's; on the target's panels only) or ``census`` / ``triangle`` / ``own`` (the RC's:
    the Hopf crossings of its census, the records, the fixed points tracked on its corner -- its Hopf curve, fold and Zero-Hopf point).
    Returns the indices into ORDER of the labels present."""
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
        for key, ls, lab in (("hopf_P2", "--", "Hopf of P$_2$"), ("hopf_P1", ":", "Hopf of P$_1$")):
            p = np.array(curves[key])
            if p.size:
                p = p[np.argsort(p[:, 1])]
                ax.plot(p[:, 0], p[:, 1], ls, color="k", lw=0.9, label=f"target: {lab}")
        f = np.array(curves["fold"])
        ax.plot(f[:, 0], f[:, 1], "-.", color="k", lw=0.9, label="target: fold of P$_1$, P$_2$")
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
    if census:
        p = np.array(census["hopf_P2"])
        if p.size:
            ax.plot(
                p[:, 0],
                p[:, 1],
                "o",
                color="w",
                mec="k",
                ms=2.6 if zoom else 2.0,
                mew=0.5,
                label="RC: Hopf of P$_2$ (census)",
            )
    if own is not None:
        import matplotlib.patheffects as pe

        cols = own["columns"]
        edge = [pe.withStroke(linewidth=2.6, foreground="k")]
        h = np.array([[e["a"], min(e["hopf"])] for e in cols if e["hopf"]])
        fo = np.array([[e["a"], e["fold"]] for e in cols if e["fold"] is not None])
        for pts, ls, lab in (
            (h, "-", "RC: Hopf of its inner fixed point (tracked)"),
            (fo, "--", "RC: fold of its two fixed points (tracked)"),
        ):
            if pts.size:
                ax.plot(pts[:, 0], pts[:, 1], ls, color="w", lw=1.1, path_effects=edge, label=lab)
        if own.get("zero_hopf"):
            ax.plot(
                *own["zero_hopf"],
                "*",
                color="k",
                mec="w",
                ms=11,
                mew=0.9,
                zorder=5,
                label="RC: Zero-Hopf point (tracked)",
            )
    if triangle is not None:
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
            label="records (the triangle's vertices)",
        )
    ax.set_xlim(a[0] - da, a[-1] + da)
    ax.set_ylim(c[0] - dc, c[-1] + dc)
    ax.set_xlabel("$a$")
    ax.set_ylabel("$c$")
    ax.set_title(title, fontsize=8.5)
    return {int(v) for v in np.unique(img[np.isfinite(img)])}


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
    args = ap.parse_args()
    curves = read_json(OUTPUTS / args.curves / "metrics" / "curves.json")
    snap = read_json(OUTPUTS / args.mixture / "metrics" / "config_snapshot.json")
    tri = snap["config"]["triangle"]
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
    own = (
        read_json(OUTPUTS / args.zh_fixed_points / "metrics" / "events.json")
        if (OUTPUTS / args.zh_fixed_points / "metrics" / "events.json").exists()
        else None
    )
    kinds = {"truth": read_kinds(args.sections_truth), "mixture": read_kinds(args.sections_mixture)}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7}
    )
    corners = "zh_truth" in planes or "zh_mixture" in planes
    if corners:
        fig, axes = plt.subplots(
            2, 2, figsize=(7.2, 7.6), gridspec_kw={"width_ratios": [1.35, 1.0], "hspace": 0.32, "wspace": 0.28}
        )
    else:  # the two planes side by side
        fig, row = plt.subplots(1, 2, figsize=(7.2, 4.0), gridspec_kw={"wspace": 0.28})
        axes = np.array([[row[0], None], [row[1], None]], dtype=object)
    rnd = snap.get("reservoir", {}).get("input_layer") == "random"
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
            + (" (random input layer)" if rnd else "")
            + ": three records mixed",
            census=curves.get(args.mixture),
            triangle=tri,
            kinds=kinds["mixture"],
        )
    if "zh_mixture" in planes:
        present |= draw_plane(
            axes[1, 1],
            planes["zh_mixture"],
            "(d) RC: its own fold, Hopf curve and Zero-Hopf point"
            if own
            else "(d) RC, where its Hopf curve of P$_2$ reaches the target's fold",
            census=None if own else curves.get(args.zh_mixture[0]),
            own=own,
            zoom=True,
        )
    labels = [ORDER[i] for i in sorted(present)]
    hs = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[k]) for k in labels]
    h2, l2 = [], []  # the target's curves (from (a)) and the RC's own marks (from (c)), each once
    for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
        if ax is None:
            continue
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in l2:
                h2.append(h)
                l2.append(l)
    # above the panels' titles: hung from the top of the tall 2 x 2 figure; stacked on the titles of the short 1 x 2 one
    where = (
        dict(loc="upper center", bbox_to_anchor=(0.5, 1.01))
        if corners
        else dict(loc="lower center", bbox_to_anchor=(0.5, 0.93))
    )
    fig.legend(hs + h2, labels + l2, ncol=6, frameon=False, fontsize=6.5, **where)
    out = figure_dir(args.out)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{args.name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / f"{args.name}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
