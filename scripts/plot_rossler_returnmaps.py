"""The first-return maps of Fig. 2 at three points of the diagonal -- a spiral, a screw and a funnel attractor of the target -- for the
target (top) and the RC (bottom), from the committed section metrics (``rossler_sections`` of the two diagonal runs) and the sequences in
raw/sections.npz: Barrio's section -y at x = x_P2 (dx/dt > 0), s_n -> s_{n+1}, with the binned medians and the extrema counted.
The three points: for each kind, among the points where the target and the RC are both of that kind, the one in the middle of the longest
run of such points along the diagonal (if there is none, the target's alone).
    python scripts/plot_rossler_returnmaps.py  ->  figures/rossler_full_observe/return_maps.png and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import OUTPUTS, figure_dir, read_csv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcbif.rossler_plane import return_map_extrema  # noqa: E402

KINDS = ("spiral", "screw", "funnel")


def pick(truth, mixture, kind):
    """The index of the example point of ``kind`` (see the module docstring), or None."""
    tk = {int(r["index"]): r.get("kind_y") for r in truth}; mk = {int(r["index"]): r.get("kind_y") for r in mixture}
    for both in (True, False):
        idx = sorted(i for i, k in tk.items() if k == kind and (not both or mk.get(i) == kind))
        if not idx:
            continue
        runs, cur = [], [idx[0]]
        for i in idx[1:]:
            if i == cur[-1] + 1:
                cur.append(i)
            else:
                runs.append(cur); cur = [i]
        runs.append(cur); best = max(runs, key=len)
        return best[len(best) // 2]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--truth", default="rossler_full_observe/sections_diag_truth"); ap.add_argument("--mixture", default="rossler_full_observe/sections_diag_mixture")
    ap.add_argument("--out", default="rossler_full_observe"); args = ap.parse_args()
    T = read_csv(OUTPUTS / args.truth / "metrics" / "sections.csv"); M = read_csv(OUTPUTS / args.mixture / "metrics" / "sections.csv")
    zt = np.load(OUTPUTS / args.truth / "raw" / "sections.npz"); zm = np.load(OUTPUTS / args.mixture / "raw" / "sections.npz")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8))
    for j, kind in enumerate(KINDS):
        i = pick(T, M, kind)
        for row, (rows, z, who, col) in enumerate(((T, zt, "target", "0.35"), (M, zm, "RC", "#c0392b"))):
            ax = axes[row, j]
            if i is None or f"y_{i:05d}" not in z.files:
                ax.text(0.5, 0.5, "none", ha="center", va="center", transform=ax.transAxes); ax.set_axis_off(); continue
            s = np.asarray(z[f"y_{i:05d}"], float); r = next(x for x in rows if int(x["index"]) == i); res = return_map_extrema(s)
            ax.scatter(s[:-1], s[1:], s=1.2, color=col, linewidths=0, alpha=0.6, rasterized=True)
            m = res["mask"]; ax.plot(res["centres"][m], res["medians"][m], "-", color="k", lw=0.6)
            lo, hi = s.min(), s.max(); ax.plot([lo, hi], [lo, hi], color="0.7", lw=0.5)
            ax.set_title(f"{who}: {r.get('kind_y')} ({res['count']} extrema)\n(a, c) = ({r['a']:.3f}, {r['c']:.2f})", fontsize=7.5)
            ax.set_xlabel("$s_n$"); ax.set_ylabel("$s_{n+1}$")
    fig.tight_layout(); out = figure_dir(args.out)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"return_maps.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig); print("saved", out / "return_maps.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
