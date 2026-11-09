"""The bifurcation diagrams of the Fig. 2 plane along lines of its grid: in the c direction at a few values of a (``--along c``, the
default) or in the a direction at a few values of c (``--along a``), the x maxima of the rank-1 attractor against the coordinate that
varies, on the plane's own grid (step 0.1 in c, 0.01 in a), the target in the left column and the RC (the mixture of the triangle's
vertex models) in the right, each coloured by its own label; shaded where the line is outside the triangle. From the committed plane.csv
and the x maxima of the attractors' tails in raw/attractors.npz of the two ``rossler_plane`` runs (no new computation).
    python scripts/plot_rossler_clines.py [--along c] [--at 0.12 0.16 0.2 0.24 0.28] [--cmax 10]  ->  figures/rossler_full_observe/c_lines.png
    python scripts/plot_rossler_clines.py --along a [--at 3]                                     ->  figures/rossler_full_observe/a_lines.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rossler_plane import COLOURS, ORDER  # noqa: E402
from plot_style import OUTPUTS, figure_dir, read_csv  # noqa: E402


def colour(lab):
    return COLOURS.get(lab, "#ff7f0e" if str(lab).startswith("period") else "k")


def spans(cs, outside, half):
    """The runs of consecutive grid points that are outside the triangle, as (lo, hi) intervals."""
    out, k = [], 0
    while k < len(cs):
        if outside[k]:
            j = k
            while j + 1 < len(cs) and outside[j + 1]:
                j += 1
            out.append((cs[k] - half, cs[j] + half))
            k = j + 1
        else:
            k += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="rossler_full_observe/plane_truth")
    ap.add_argument("--mixture", default="rossler_full_observe/plane_mixture")
    ap.add_argument("--along", choices=("c", "a"), default="c", help="the coordinate that varies along each line")
    ap.add_argument(
        "--at",
        nargs="+",
        type=float,
        default=None,
        help="the fixed coordinate of each line (default a = 0.12 0.16 0.2 0.24 0.28 along c; c = 3 along a)",
    )
    ap.add_argument("--cmax", type=float, default=10.0, help="along c: the upper end of the lines")
    ap.add_argument("--out", default="rossler_full_observe")
    args = ap.parse_args()
    var, fixed = ("c", "a") if args.along == "c" else ("a", "c")
    at = args.at or ([0.12, 0.16, 0.20, 0.24, 0.28] if var == "c" else [3.0])
    runs = {
        k: (read_csv(OUTPUTS / v / "metrics" / "plane.csv"), np.load(OUTPUTS / v / "raw" / "attractors.npz"))
        for k, v in (("target", args.truth), ("RC", args.mixture))
    }
    inside = {(round(float(r["a"]), 6), round(float(r["c"]), 6)): r.get("inside") for r in runs["RC"][0]}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7}
    )
    n = len(at)
    fig, axes = plt.subplots(n, 2, figsize=(7.4, 1.55 * n + 0.7), sharex=True, sharey="row", squeeze=False)
    present = set()
    for i, v0 in enumerate(at):
        for j, k in enumerate(("target", "RC")):
            ax = axes[i, j]
            rows, z = runs[k]
            sel = sorted(
                (
                    r
                    for r in rows
                    if abs(float(r[fixed]) - v0) < 1e-6 and (var == "a" or float(r["c"]) <= args.cmax + 1e-9)
                ),
                key=lambda r: float(r[var]),
            )
            xs = np.array([float(r[var]) for r in sel])
            half = 0.5 * float(np.min(np.diff(xs))) if xs.size > 1 else 0.05
            for r in sel:
                key = f"sec_{int(r['index']):05d}"
                v = np.asarray(z[key], float) if key in z.files else np.zeros(0)
                if v.size:
                    ax.scatter(
                        np.full(v.size, float(r[var])),
                        v,
                        s=1.6,
                        color=colour(r["label"]),
                        linewidths=0,
                        rasterized=True,
                    )
                    present.add(r["label"])
            outside = np.array(
                [inside.get((round(float(r["a"]), 6), round(float(r["c"]), 6))) is not True for r in sel]
            )
            for lo, hi in spans(xs, outside, half):
                ax.axvspan(lo, hi, color="0.93", lw=0, zorder=0)
            ax.text(0.01, 0.95, f"${fixed}$ = {v0:g}", transform=ax.transAxes, va="top", fontsize=8)
            if i == 0:
                ax.set_title("target" if k == "target" else "RC: three records mixed", fontsize=8.5)
            if j == 0:
                ax.set_ylabel("$x$ maxima")
            if i == n - 1:
                ax.set_xlabel(f"${var}$")
    labs = [lab for lab in ORDER if lab in present and lab != "diverged"]
    hs = [plt.Line2D([], [], marker="s", ls="", color=colour(lab), ms=5, label=lab) for lab in labs] + [
        plt.Rectangle((0, 0), 1, 1, color="0.93", label="outside the triangle")
    ]
    fig.legend(
        handles=hs, loc="upper center", ncol=min(len(hs), 7), bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6.5
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = figure_dir(args.out) / f"{var}_lines.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
