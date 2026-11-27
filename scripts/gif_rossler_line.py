"""The animated line of the Fig. 2 plane in the a direction (the ``c_line`` runs: c = 5), one frame per point (every ``--every``-th):
the orbits in (x, y, z) alone, large, side by side -- the target, the RC (the mixture of the triangle's vertex models) and the
baseline with a random input layer -- each the rank-1 attractor's orbit coloured by its label (the colours of the plane; a dot
where it rests on a fixed point, its label alone where it diverged), the three panels in one box shared by every frame. From the
committed plane.csv and the orbits in raw/tails.npz of the three runs (no new computation).
    python scripts/gif_rossler_line.py [--truth rossler_full_observe/c_line_truth] [--mixture ...c_line_mixture]
        [--baseline ...c_line_mixture_random] [--every 1] [--frames "0.2 0.3"] [--dpi 80]
        -> figures/rossler_full_observe/c_line.gif, or one png per value of --frames (c_line_<a>.png)
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting.files import OUTPUTS, figure_dir, read_csv  # noqa: E402
from plotting.rossler import colour  # noqa: E402

FRAME_MS = 60  # how long a frame of the animation is shown, in milliseconds
VIEW = (24.0, -60.0)  # the elevation and the azimuth of the orbit panels
PANELS = (
    ("truth", "target"),
    ("mixture", "RC: three records mixed"),
    ("baseline", "baseline: random input layer"),
)  # the runs, left to right, and how each panel is named


def load_run(name):
    """A run of the line: {a: row} and {a: orbit} (the points whose orbit settled)."""
    base = OUTPUTS / name
    rows = {round(float(r["a"]), 6): r for r in read_csv(base / "metrics" / "plane.csv")}
    z = np.load(base / "raw" / "tails.npz")
    tails = {
        a: np.asarray(z[f"tail_{int(r['index']):05d}"], float)
        for a, r in rows.items()
        if f"tail_{int(r['index']):05d}" in z.files
    }
    return rows, tails


def box(runs):
    """The box of the panels, shared by every frame: from the 2nd and the 98th percentile of the orbits' extents (an orbit far
    outside them is cut at the box)."""
    tails = [t for _, tl in runs.values() for t in tl.values() if np.all(np.isfinite(t))]
    lo = np.percentile([t.min(axis=0) for t in tails], 2, axis=0)
    hi = np.percentile([t.max(axis=0) for t in tails], 98, axis=0)
    pad = 0.04 * (hi - lo)
    return tuple((float(a), float(b)) for a, b in zip(lo - pad, hi + pad))


def equilibrium(r):
    """The stable equilibrium a row of the target rests on where its record leaves: (x, y, z), or None."""
    for name in ("P2", "P1"):
        if r.get(f"{name}_stable") is True:
            return np.array([r[f"{name}_x"], r[f"{name}_y"], r[f"{name}_z"]], float)
    return None


def panel(ax, key, name, r, tail, lims):
    """One panel at one point: the orbit coloured by its label, a dot on a fixed point, the label alone where it diverged."""
    lab = r["label"]
    col = colour(lab)
    if tail is not None and np.ptp(tail, axis=0).max() >= 1e-3:
        ax.plot(tail[:, 0], tail[:, 1], tail[:, 2], lw=0.45, color=col, alpha=0.9)
    elif tail is not None or lab == "fixed point":  # at rest on a fixed point: mark it
        q = tail[-1] if tail is not None else equilibrium(r)
        if q is not None:
            ax.plot([q[0]], [q[1]], [q[2]], "o", color=col, ms=8)
    else:  # no orbit to draw (it diverged)
        ax.text2D(0.5, 0.5, lab, transform=ax.transAxes, ha="center", fontsize=12, color="0.45")
    ax.set_xlim(*lims[0])
    ax.set_ylim(*lims[1])
    ax.set_zlim(*lims[2])
    ax.view_init(elev=VIEW[0], azim=VIEW[1])
    ax.set_box_aspect((1.0, 1.0, 0.9), zoom=1.05)
    ax.set_xlabel("$x$", labelpad=0)
    ax.set_ylabel("$y$", labelpad=0)
    ax.set_zlabel("$z$", labelpad=0)
    ax.tick_params(labelsize=7, pad=0)
    where = " (outside the triangle)" if key != "truth" and r.get("inside") is not True else ""
    ax.set_title(f"{name}{where}\n{lab}", fontsize=10, color="k")


def draw(runs, a, c0, lims):
    """The frame at the point ``a``: the three panels side by side."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14.0, 5.2))
    for j, (key, name) in enumerate(PANELS):
        rows, tails = runs[key]
        ax = fig.add_subplot(1, 3, j + 1, projection="3d")
        panel(ax, key, name, rows[a], tails.get(a), lims)
    fig.suptitle(
        f"the line $c$ = {c0:g} (RC: $\\hat c$ = {c0:g}):  $a$ = {a:.3f} (RC: $\\hat a$ = {a:.3f})", fontsize=12
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.03, wspace=0.05)
    return fig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="rossler_full_observe/c_line_truth")
    ap.add_argument("--mixture", default="rossler_full_observe/c_line_mixture")
    ap.add_argument("--baseline", default="rossler_full_observe/c_line_mixture_random")
    ap.add_argument("--every", type=int, default=1, help="every n-th point of the line")
    ap.add_argument("--frames", default="", help="space-separated values of a: save those frames as png and no gif")
    ap.add_argument("--dpi", type=int, default=80)
    args = ap.parse_args()
    runs = {"truth": load_run(args.truth), "mixture": load_run(args.mixture), "baseline": load_run(args.baseline)}
    grid = np.array(sorted(runs["truth"][0]))
    c0 = float(next(iter(runs["truth"][0].values()))["c"])
    lims = box(runs)
    out = figure_dir("rossler_full_observe")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.frames:
        for v in (float(s) for s in args.frames.split()):
            a = float(grid[int(np.argmin(np.abs(grid - v)))])
            fig = draw(runs, a, c0, lims)
            fn = out / f"c_line_{a:g}.png"
            fig.savefig(fn, dpi=args.dpi)
            plt.close(fig)
            print("saved", fn)
        return 0
    from PIL import Image

    frames = []
    for a in grid[:: args.every]:
        fig = draw(runs, float(a), c0, lims)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=args.dpi)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    fn = out / "c_line.gif"
    frames[0].save(fn, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)
    print("saved", fn, len(frames), "frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
