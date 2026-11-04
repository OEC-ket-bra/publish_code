"""How much each entry of M = W_out W~_in varies over the machines of a ``rossler_circle`` run: one violin per entry (its value
minus its mean over the machines), the machines as dots coloured by their angle on the ellipse, the standard deviation above.
Left: linear axis; right: the same on a symmetric log axis (linear within 1e-3), so the small entries can be read too.
    python scripts/plot_rossler_M_entries.py [--experiment rossler_ac_circle]  ->  figures/<experiment>/M_entries.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import OUTPUTS, figure_dir, read_csv  # noqa: E402

NAMES = [f"M{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)]


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", default="rossler_ac_circle"); args = ap.parse_args()
    rows = [r for r in read_csv(OUTPUTS / args.experiment / "metrics" / "circle.csv") if r["M11"] is not None]
    X = np.array([[r[n] for n in NAMES] for r in rows]); D = X - X.mean(axis=0); sd = X.std(axis=0)
    th = np.array([r["theta"] for r in rows])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7})
    cmap = plt.get_cmap("twilight"); col = cmap(((th - th.min()) / (2 * np.pi)) % 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4))
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, D.shape[0])          # horizontal spread of the dots only (no data is drawn at random)
    for ax, symlog in zip(axes, (False, True)):
        parts = ax.violinplot([D[:, j] for j in range(9)], positions=np.arange(1, 10), widths=0.8, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor("0.85"); b.set_edgecolor("0.55"); b.set_alpha(1.0)
        for j in range(9):
            ax.scatter(np.full(D.shape[0], j + 1) + jitter, D[:, j], s=10, c=col, edgecolors="none", zorder=3)
        ax.axhline(0, color="0.7", lw=0.5, zorder=0)
        ax.set_xticks(np.arange(1, 10)); ax.set_xticklabels([f"$M_{{{n[1:]}}}$\n{sd[j]:.1e}" for j, n in enumerate(NAMES)], fontsize=6.3)
        ax.set_xlabel(r"entry of $M = W_{\rm out}\tilde W_{\rm in}$ (below it: its standard deviation over the machines)")
        ax.set_ylabel("value minus its mean over the machines")
        if symlog:
            ax.set_yscale("symlog", linthresh=1e-3, linscale=0.6); ax.set_title("symmetric log axis (linear within 1e-3)", fontsize=8.5)
        else:
            ax.set_title(f"{D.shape[0]} machines on the ellipse through the triangle (linear axis)", fontsize=8.5)
    fig.tight_layout(); out = figure_dir(args.experiment) / "M_entries.png"; fig.savefig(out, dpi=200); plt.close(fig); print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
