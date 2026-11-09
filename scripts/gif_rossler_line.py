"""The animated walk along a line of the Rossler (a, c) plane (a ``rossler_plane`` path run of the target and of the mixture, with their
``rossler_sections`` runs over every point and with orbit tails), one frame per point, from the committed metrics and the raw tails:
    top left     the target's and the RC's orbit tails overlaid in (x, y, z): the target grey, the RC coloured by its label and (if
                 chaotic) by the kind of its Barrio section
    top middle   the first-return map of Barrio's section (-y at x = x_P2, dx/dt > 0): the target grey, the RC coloured, the diagonal
    top right    the eigenvalues of the closed loop A + W_in W_out at this point: the N - 3 that training leaves where A_0 has them
                 (spectrum.csv, grey) and the three it moves (enlarged; the modulus of the moved pair in the legend), the unit circle
    bottom       the bifurcation diagram along the line (x maxima of the rank-1 attractor; the target grey, the RC by label), the cursor
    python scripts/gif_rossler_line.py [--line line_c4] [--group rossler_full_observe] [--truth-group <group of the target's runs>] [--frames "0.23 0.33"] [--dpi 80] [--view 24 -58]
        -> figures/<group>/<line>.gif, or one png per value of --frames (figures/<group>/<line>_a<value>.png)
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rossler_line import parse_complex  # noqa: E402
from plot_rossler_plane import COLOURS  # noqa: E402
from plot_style import OUTPUTS, figure_dir, read_csv, read_json  # noqa: E402

KINDS = ("spiral", "screw", "funnel")


def colour(label, kind=None):
    if label == "chaotic":
        return COLOURS.get(f"chaotic: {kind}" if kind in KINDS else "chaotic: other", COLOURS.get("chaotic", "#c0392b"))
    return COLOURS.get(label, "#ff7f0e" if str(label).startswith("period") else "k")


def load(group, line, truth_group=None):
    out = {}
    for model in ("truth", "mixture"):
        g = (truth_group or group) if model == "truth" else group
        base = OUTPUTS / g / f"{line}_{model}"
        sec = OUTPUTS / g / f"sections_{line}_{model}"
        rows = sorted(read_csv(base / "metrics" / "plane.csv"), key=lambda r: int(r["index"]))
        maxima = {
            int(round(float(q["t"]) * (len(rows) - 1))): (
                np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
            )
            for q in read_csv(base / "metrics" / "maxima.csv")
        }
        kinds = (
            {int(r["index"]): r for r in read_csv(sec / "metrics" / "sections.csv")}
            if (sec / "metrics" / "sections.csv").exists()
            else {}
        )
        z = np.load(sec / "raw" / "sections.npz") if (sec / "raw" / "sections.npz").exists() else None
        pts = []
        for k, r in enumerate(rows):
            i = int(r["index"])
            s = kinds.get(i, {})
            pts.append(
                {
                    "a": float(r["a"]),
                    "c": float(r["c"]),
                    "label": r["label"],
                    "inside": r.get("inside") is True,
                    "xmax": maxima.get(k, np.zeros(0)),
                    "kind": s.get("kind_y") if r["label"] in ("chaotic", "unresolved") else None,
                    "count": s.get("count_y"),
                    "moving": parse_complex(r.get("moving_eigs")),
                    "tail": (
                        np.asarray(z[f"tail_{i:05d}"], float) if z is not None and f"tail_{i:05d}" in z.files else None
                    ),
                    "ys": (
                        np.asarray(z[f"y_{i:05d}"], float) if z is not None and f"y_{i:05d}" in z.files else np.zeros(0)
                    ),
                }
            )
        out[model] = pts
    snap = read_json(OUTPUTS / group / f"{line}_mixture" / "metrics" / "config_snapshot.json")
    spec = OUTPUTS / group / f"{line}_mixture" / "metrics" / "spectrum.csv"
    out["fixed"] = (
        np.array([complex(r["re"], r["im"]) for r in read_csv(spec) if not r["moved_by_training"]])
        if spec.exists()
        else np.zeros(0, complex)
    )
    return out, snap


def limits(pts_all):
    """Axis limits common to every frame: the 1st ... 99th percentiles over the points of each point's own extremes of its orbit tail
    (x, y, z) and of its section values (one stray attractor far from the others does not stretch every frame; its own frame widens
    to hold it, see ``draw``)."""
    lo = np.array([p["tail"].min(axis=0) for pts in pts_all for p in pts if p["tail"] is not None])
    hi = np.array([p["tail"].max(axis=0) for pts in pts_all for p in pts if p["tail"] is not None])
    if not lo.size:
        return (-12, 12), (-12, 12), (0, 30), (0, 12)
    pad = 0.5
    L = np.percentile(lo, 1, axis=0) - pad
    H = np.percentile(hi, 99, axis=0) + pad
    ys = [p["ys"] for pts in pts_all for p in pts if p["ys"].size]
    ylo = np.percentile([v.min() for v in ys], 1) if ys else 0.0
    yhi = np.percentile([v.max() for v in ys], 99) if ys else 12.0
    return (L[0], H[0]), (L[1], H[1]), (max(0.0, L[2]), H[2]), (max(0.0, ylo - pad), yhi + pad)


def widen(lim, values, pad=0.5):
    """The limits widened to hold this frame's own values."""
    v = np.asarray(values, float)
    return lim if v.size == 0 else (min(lim[0], float(v.min()) - pad), max(lim[1], float(v.max()) + pad))


def upper_pair(moving):
    """The member of the moved complex pair with positive imaginary part (nan where the three moved eigenvalues are all real)."""
    v = moving[moving.imag > 1e-9]
    return v[np.argmax(v.imag)] if v.size else complex(np.nan, np.nan)


def draw(data, snap, i, lims, view=(24.0, -58.0)):
    import matplotlib.pyplot as plt

    t, m = data["truth"][i], data["mixture"][i]
    grid = np.array([p["a"] for p in data["mixture"]])
    c0 = m["c"]
    xl, yl, zl, sl = lims
    for p in (t, m):
        if p["tail"] is not None:
            xl = widen(xl, p["tail"][:, 0])
            yl = widen(yl, p["tail"][:, 1])
            zl = widen(zl, p["tail"][:, 2])
        sl = widen(sl, p["ys"])
    col = colour(m["label"], m["kind"])
    fig = plt.figure(figsize=(13.0, 9.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.7, 1.0], width_ratios=[1.65, 1.0, 1.0], hspace=0.28, wspace=0.5)
    ax3 = fig.add_subplot(gs[0, 0], projection="3d")
    axr = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[0, 2])
    axb = fig.add_subplot(gs[1, :])

    # the two orbits overlaid in (x, y, z)
    def desc(p):
        kind = (
            f" ({p['kind']}, {int(p['count'])} extrema)"
            if p["kind"] and p["count"] is not None
            else (f" ({p['kind']})" if p["kind"] else "")
        )
        return f"{p['label']}{kind}"

    for p, who, cc, lw, zo in ((t, "target", "0.4", 0.45, 1), (m, "RC: three records mixed", col, 0.55, 2)):
        if p["tail"] is not None:
            ax3.plot(
                p["tail"][:, 0], p["tail"][:, 1], p["tail"][:, 2], lw=lw, color=cc, alpha=0.9, label=who, zorder=zo
            )
        else:
            ax3.text2D(
                0.5,
                0.55 - 0.1 * zo,
                f"{who}: {p['label']}",
                transform=ax3.transAxes,
                ha="center",
                va="center",
                fontsize=11,
                color=cc,
            )
    ax3.set_xlim(*xl)
    ax3.set_ylim(*yl)
    ax3.set_zlim(*zl)
    ax3.set_xlabel("$x$", labelpad=2)
    ax3.set_ylabel("$y$", labelpad=2)
    ax3.set_zlabel("$z$", labelpad=2)
    ax3.view_init(elev=view[0], azim=view[1])
    ax3.tick_params(labelsize=7, pad=1)
    ax3.set_box_aspect((4.0, 4.0, 3.2), zoom=1.18)
    leg = ax3.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.97))
    for h in leg.get_lines():
        h.set_linewidth(2.0)  # the orbits are drawn thin; their legend keys need not be
    ax3.set_title(f"target: {desc(t)}\nRC: {desc(m)}", fontsize=9.5, pad=0)
    # the first-return map of Barrio's section
    axr.plot([sl[0], sl[1]], [sl[0], sl[1]], color="0.8", lw=0.6)
    for p, cc, ms, lab in ((t, "0.45", 3.0, "target"), (m, col, 2.2, "RC")):
        if p["ys"].size > 1:
            axr.plot(p["ys"][:-1], p["ys"][1:], ".", color=cc, ms=ms, alpha=0.7 if lab == "target" else 0.9, label=lab)
    axr.set_xlim(*sl)
    axr.set_ylim(*sl)
    axr.set_aspect("equal")
    axr.set_xlabel("$-y_n$")
    axr.set_ylabel("$-y_{n+1}$")
    axr.legend(fontsize=8, loc="lower right")
    axr.set_title("Barrio's section: first-return map", fontsize=9.5)
    # the closed loop's spectrum at this point
    mv = np.asarray(m["moving"], complex)
    fixed = data["fixed"]
    th = np.linspace(0.0, 2.0 * np.pi, 400)
    axc.plot(np.cos(th), np.sin(th), color="0.78", lw=0.7)
    axc.scatter(
        fixed.real, fixed.imag, s=3, color="0.55", linewidths=0, label=f"{fixed.size} not moved by training", zorder=2
    )
    if mv.size:
        pair = upper_pair(mv)
        mod = f", |pair| = {abs(pair):.4f}" if np.isfinite(pair.real) else ""
        axc.scatter(
            mv.real,
            mv.imag,
            s=46,
            color="#1f77b4",
            edgecolors="k",
            linewidths=0.6,
            label=f"the 3 moved by training{mod}",
            zorder=4,
        )
    axc.set_aspect("equal")
    axc.set_xlim(-1.12, 1.12)
    axc.set_ylim(-1.12, 1.12)
    axc.set_xlabel("Re")
    axc.set_ylabel("Im")
    axc.set_title("eigenvalues of $A + W_{\\rm in} W_{\\rm out}$", fontsize=9.5)
    axc.legend(fontsize=7, loc="lower left", markerscale=1.0)
    # the bifurcation diagram along the line
    present = []
    for pts, who in ((data["truth"], "target"), (data["mixture"], "RC")):
        for p in pts:
            v = p["xmax"]
            if v.size:
                axb.scatter(
                    np.full(v.size, p["a"]) + (0.0007 if who == "RC" else 0.0),
                    v,
                    s=1.6 if who == "RC" else 1.4,
                    color=colour(p["label"], p["kind"]) if who == "RC" else "0.7",
                    linewidths=0,
                    rasterized=True,
                )
                if who == "RC":
                    key = (p["label"], p["kind"] if p["label"] == "chaotic" and p["kind"] in KINDS else None)
                    if key not in present:
                        present.append(key)
    outside = [p["a"] for p in data["mixture"] if not p["inside"]]
    if outside:
        h = 0.5 * (grid[1] - grid[0])
        k = 0
        ins = np.array([p["inside"] for p in data["mixture"]])
        while k < len(grid):
            if not ins[k]:
                j = k
                while j + 1 < len(grid) and not ins[j + 1]:
                    j += 1
                axb.axvspan(grid[k] - h, grid[j] + h, color="0.93", lw=0, zorder=0)
                k = j + 1
            else:
                k += 1
    order = list(COLOURS)
    for lab, kind in sorted(
        (k for k in present if k[0] != "diverged"),
        key=lambda k: (order.index(k[0]) if k[0] in order else 99, KINDS.index(k[1]) if k[1] in KINDS else 9),
    ):
        axb.plot([], [], "s", color=colour(lab, kind), ms=5, label=f"RC: {lab}" + (f" ({kind})" if kind else ""))
    axb.scatter([], [], s=8, color="0.7", label="target")
    axb.fill_between([], [], color="0.93", label="outside the triangle")
    axb.axvline(m["a"], color="k", lw=2.0, alpha=0.5)
    axb.set_xlim(grid.min() - 0.005, grid.max() + 0.005)
    axb.set_xlabel("$a$")
    axb.set_ylabel("$x$ maxima")
    axb.legend(fontsize=7, ncol=7, loc="upper left")
    axb.set_title(
        f"the line $c$ = {c0:g}: $x$ maxima of the rank-1 attractor against $a$ (grey = target); the cursor at $a$ = {m['a']:.3f}",
        fontsize=10,
    )
    fig.suptitle(
        f"$c$ = {c0:g}, $a$ = {m['a']:.3f}  (point {i + 1} of {len(grid)}; the triangle TA = {', '.join(f'({u:g}, {v:g})' for u, v in snap['config']['triangle'])})",
        fontsize=11,
    )
    return fig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", default="line_c4")
    ap.add_argument("--group", default="rossler_full_observe")
    ap.add_argument("--truth-group", default=None, help="the group of the target's runs (default: --group)")
    ap.add_argument("--frames", default="", help="space-separated values of a: save those frames as png and no gif")
    ap.add_argument("--dpi", type=int, default=80)
    ap.add_argument(
        "--view",
        type=float,
        nargs=2,
        default=(24.0, -58.0),
        metavar=("ELEV", "AZIM"),
        help="the viewpoint of the (x, y, z) panel",
    )
    args = ap.parse_args()
    data, snap = load(args.group, args.line, args.truth_group)
    grid = np.array([p["a"] for p in data["mixture"]])
    lims = limits([data["truth"], data["mixture"]])
    out = figure_dir(args.group)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.frames:
        for v in (float(s) for s in args.frames.split()):
            i = int(np.argmin(np.abs(grid - v)))
            fig = draw(data, snap, i, lims, tuple(args.view))
            fn = out / f"{args.line}_a{grid[i]:.3f}.png"
            fig.savefig(fn, dpi=args.dpi, bbox_inches="tight")
            plt.close(fig)
            print("saved", fn)
        return 0
    from PIL import Image

    frames = []
    for i in range(len(grid)):
        fig = draw(data, snap, i, lims, tuple(args.view))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=args.dpi)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    fn = out / f"{args.line}.gif"
    frames[0].save(fn, save_all=True, append_images=frames[1:], duration=150, loop=0)
    print("saved", fn, len(frames), "frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
