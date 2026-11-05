"""The animated walk along a line of the Rossler (a, c) plane (a ``rossler_plane`` path run of the target and of the mixture, with their
``rossler_sections`` runs over every point and with orbit tails), one frame per point, from the committed metrics and the raw tails:
    top left     the target's orbit tail in the (x, y) plane, its label and (if chaotic) the kind of its Barrio section
    top middle   the RC's orbit tail, coloured by its label and kind
    top right    the first-return map of Barrio's section (-y at x = x_P2, dx/dt > 0): the target grey, the RC coloured, the diagonal
    bottom       the bifurcation diagram along the line (x maxima of the rank-1 attractor; the target grey, the RC by label), the cursor
    python scripts/gif_rossler_line.py [--line line_c3] [--group rossler_full_observe] [--frames "0.35 0.37"] [--dpi 80]
        -> figures/<group>/<line>.gif, or one png per value of --frames (figures/<group>/<line>_a<value>.png)
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rossler_plane import COLOURS  # noqa: E402
from plot_style import OUTPUTS, figure_dir, read_csv, read_json  # noqa: E402

KINDS = ("spiral", "screw", "funnel")


def colour(label, kind=None):
    if label == "chaotic":
        return COLOURS.get(f"chaotic: {kind}" if kind in KINDS else "chaotic: other", COLOURS.get("chaotic", "#c0392b"))
    return COLOURS.get(label, "#ff7f0e" if str(label).startswith("period") else "k")


def load(group, line):
    out = {}
    for model in ("truth", "mixture"):
        base = OUTPUTS / group / f"{line}_{model}"; sec = OUTPUTS / group / f"sections_{line}_{model}"
        rows = sorted(read_csv(base / "metrics" / "plane.csv"), key=lambda r: int(r["index"]))
        maxima = {int(round(float(q["t"]) * (len(rows) - 1))): (np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)) for q in read_csv(base / "metrics" / "maxima.csv")}
        kinds = {int(r["index"]): r for r in read_csv(sec / "metrics" / "sections.csv")} if (sec / "metrics" / "sections.csv").exists() else {}
        z = np.load(sec / "raw" / "sections.npz") if (sec / "raw" / "sections.npz").exists() else None
        pts = []
        for k, r in enumerate(rows):
            i = int(r["index"]); s = kinds.get(i, {})
            pts.append({"a": float(r["a"]), "c": float(r["c"]), "label": r["label"], "inside": r.get("inside") is True, "xmax": maxima.get(k, np.zeros(0)),
                        "kind": s.get("kind_y") if r["label"] in ("chaotic", "unresolved") else None, "count": s.get("count_y"),
                        "tail": (np.asarray(z[f"tail_{i:05d}"], float) if z is not None and f"tail_{i:05d}" in z.files else None),
                        "ys": (np.asarray(z[f"y_{i:05d}"], float) if z is not None and f"y_{i:05d}" in z.files else np.zeros(0))})
        out[model] = pts
    snap = read_json(OUTPUTS / group / f"{line}_mixture" / "metrics" / "config_snapshot.json")
    return out, snap


def limits(pts_all):
    """Axis limits common to every frame: the 0.5 ... 99.5 percentiles of all orbit tails and section values (a stray attractor far from
    the others does not stretch every frame; its own frame widens to hold it, see ``draw``)."""
    tails = [p["tail"] for pts in pts_all for p in pts if p["tail"] is not None]
    if not tails:
        return (-12, 12), (-12, 12), (0, 12)
    T = np.concatenate(tails); pad = 0.5; lo, hi = np.percentile(T, [0.5, 99.5], axis=0)
    ys = np.concatenate([p["ys"] for pts in pts_all for p in pts if p["ys"].size] or [np.zeros(1)]); ylo, yhi = np.percentile(ys, [0.5, 99.5])
    return (lo[0] - pad, hi[0] + pad), (lo[1] - pad, hi[1] + pad), (max(0.0, ylo - pad), yhi + pad)


def widen(lim, values, pad=0.5):
    """The limits widened to hold this frame's own values."""
    v = np.asarray(values, float)
    return lim if v.size == 0 else (min(lim[0], float(v.min()) - pad), max(lim[1], float(v.max()) + pad))


def draw(data, snap, i, lims):
    import matplotlib.pyplot as plt
    t, m = data["truth"][i], data["mixture"][i]; grid = np.array([p["a"] for p in data["mixture"]]); c0 = m["c"]
    xl, yl, sl = lims
    for p in (t, m):
        if p["tail"] is not None:
            xl = widen(xl, p["tail"][:, 0]); yl = widen(yl, p["tail"][:, 1])
        sl = widen(sl, p["ys"])
    fig = plt.figure(figsize=(12.5, 7.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], hspace=0.32, wspace=0.28)
    axt = fig.add_subplot(gs[0, 0]); axm = fig.add_subplot(gs[0, 1]); axr = fig.add_subplot(gs[0, 2]); axb = fig.add_subplot(gs[1, :])
    for ax, p, who, col in ((axt, t, "target", "0.35"), (axm, m, "RC: three records mixed", colour(m["label"], m["kind"]))):
        if p["tail"] is not None:
            ax.plot(p["tail"][:, 0], p["tail"][:, 1], lw=0.5, color=col)
        else:
            ax.text(0.5, 0.5, p["label"], transform=ax.transAxes, ha="center", va="center", fontsize=12, color="0.4")
        kind = f" ({p['kind']}, {int(p['count'])} extrema)" if p["kind"] and p["count"] is not None else (f" ({p['kind']})" if p["kind"] else "")
        ax.set_title(f"{who}: {p['label']}{kind}", fontsize=10, color="k")
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.set_aspect("equal")
    axr.plot([sl[0], sl[1]], [sl[0], sl[1]], color="0.8", lw=0.6)
    for p, col, ms, lab in ((t, "0.45", 3.0, "target"), (m, colour(m["label"], m["kind"]), 2.2, "RC")):
        if p["ys"].size > 1:
            axr.plot(p["ys"][:-1], p["ys"][1:], ".", color=col, ms=ms, alpha=0.7 if lab == "target" else 0.9, label=lab)
    axr.set_xlim(*sl); axr.set_ylim(*sl); axr.set_aspect("equal"); axr.set_xlabel("$-y_n$"); axr.set_ylabel("$-y_{n+1}$"); axr.legend(fontsize=8, loc="lower right")
    axr.set_title("Barrio's section ($-y$ at $x = x_{P_2}$): first-return map", fontsize=10)
    present = []
    for pts, who in ((data["truth"], "target"), (data["mixture"], "RC")):
        for p in pts:
            v = p["xmax"]
            if v.size:
                axb.scatter(np.full(v.size, p["a"]) + (0.0007 if who == "RC" else 0.0), v, s=1.6 if who == "RC" else 1.4, color=colour(p["label"], p["kind"]) if who == "RC" else "0.7", linewidths=0, rasterized=True)
                if who == "RC":
                    key = (p["label"], p["kind"] if p["label"] == "chaotic" and p["kind"] in KINDS else None)
                    if key not in present:
                        present.append(key)
    outside = [p["a"] for p in data["mixture"] if not p["inside"]]
    if outside:
        h = 0.5 * (grid[1] - grid[0]); k = 0; ins = np.array([p["inside"] for p in data["mixture"]])
        while k < len(grid):
            if not ins[k]:
                j = k
                while j + 1 < len(grid) and not ins[j + 1]:
                    j += 1
                axb.axvspan(grid[k] - h, grid[j] + h, color="0.93", lw=0, zorder=0); k = j + 1
            else:
                k += 1
    order = list(COLOURS)
    for lab, kind in sorted((k for k in present if k[0] != "diverged"), key=lambda k: (order.index(k[0]) if k[0] in order else 99, KINDS.index(k[1]) if k[1] in KINDS else 9)):
        axb.plot([], [], "s", color=colour(lab, kind), ms=5, label=f"RC: {lab}" + (f" ({kind})" if kind else ""))
    axb.scatter([], [], s=8, color="0.7", label="target"); axb.fill_between([], [], color="0.93", label="outside the triangle")
    axb.axvline(m["a"], color="k", lw=2.0, alpha=0.5); axb.set_xlim(grid.min() - 0.005, grid.max() + 0.005)
    axb.set_xlabel("$a$"); axb.set_ylabel("$x$ maxima"); axb.legend(fontsize=7, ncol=6, loc="upper left")
    axb.set_title(f"the line $c$ = {c0:g}: $x$ maxima of the rank-1 attractor against $a$ (grey = target); the cursor at $a$ = {m['a']:.3f}", fontsize=10)
    fig.suptitle(f"$c$ = {c0:g}, $a$ = {m['a']:.3f}  (point {i + 1} of {len(grid)}; the triangle TA = {', '.join(f'({u:g}, {v:g})' for u, v in snap['config']['triangle'])})", fontsize=11)
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--line", default="line_c3"); ap.add_argument("--group", default="rossler_full_observe")
    ap.add_argument("--frames", default="", help="space-separated values of a: save those frames as png and no gif"); ap.add_argument("--dpi", type=int, default=80); args = ap.parse_args()
    data, snap = load(args.group, args.line); grid = np.array([p["a"] for p in data["mixture"]]); lims = limits([data["truth"], data["mixture"]]); out = figure_dir(args.group)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if args.frames:
        for v in (float(s) for s in args.frames.split()):
            i = int(np.argmin(np.abs(grid - v))); fig = draw(data, snap, i, lims); fn = out / f"{args.line}_a{grid[i]:.3f}.png"; fig.savefig(fn, dpi=args.dpi, bbox_inches="tight"); plt.close(fig); print("saved", fn)
        return 0
    from PIL import Image
    frames = []
    for i in range(len(grid)):
        fig = draw(data, snap, i, lims); buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=args.dpi); plt.close(fig); buf.seek(0); frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    fn = out / f"{args.line}.gif"; frames[0].save(fn, save_all=True, append_images=frames[1:], duration=150, loop=0); print("saved", fn, len(frames), "frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
