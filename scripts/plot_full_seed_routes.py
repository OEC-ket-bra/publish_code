"""The routes of the ``lorenz_full_seeds`` runs (Fig. 1 over reservoir seeds), one row of panels per run -- the analytic input layer
(seeds) above its control with a random input layer (seeds_random): for the line (rho) and the gain (eps), one strip per seed of the
rank-1 label along the sweep, the target's strip on top of the line's; a fixed point is painted by its name (the origin, the mirror
pair C+-, other -- off the z axis with no mirror image, the C+- of a model that breaks x -> -x -- or on the z axis); marked on each
strip the pitchfork of the origin (diamond; hollow when its pair is not a mirror pair), the RC's Hopf points (C+ down-triangle, C- up-
triangle), every flip of the side the origin's unstable branch is captured on (thick: the first that is not a one-grid-point excursion,
read as the homoclinic explosion) and the points of transient chaos (pink, above). A run without committed tables is skipped.
    python scripts/plot_full_seed_routes.py [--experiments "lorenz_full_observe_seed/seeds lorenz_full_observe_seed/seeds_random"]
        ->  figures/<group>_seed/routes.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import LABEL_COLOURS, LEG, OUTPUTS, colour, figure_dir, read_json  # noqa: E402

TRANSIENT = "#f1948a"                                   # transient chaos, as in the Fig. 1 and Fig. 3 figures
FIXED = {"origin": ("#9ecae1", None), "mirror pair": (LABEL_COLOURS["fixed point"], None), "other": (LABEL_COLOURS["fixed point"], "////"),
         "z-axis": ("#0b1d40", None)}                   # a fixed point by its name: colour, hatch
FIXED_NAMES = {"origin": "fixed point: the origin", "mirror pair": "fixed point: C+- (mirror pair)",
               "other": "fixed point: other (no mirror image)", "z-axis": "fixed point: on the z axis"}
RHO_EVENTS = (13.926, 24.06, 24.7368)                   # the target: homoclinic explosion, end of chaos, Hopf of C+-


def strip(ax, y, ev, step, hopf=True):
    names = {round(float(x), 6): c for x, c in ev.get("fixed_point_class", [])}
    for x, lab in ev["labels"]:
        c, h = FIXED.get(names.get(round(float(x), 6)), (colour(lab), None)) if lab == "fixed point" else (colour(lab), None)
        ax.barh(y, step, left=x - step / 2, height=0.8, color=c, linewidth=0, hatch=h, edgecolor="white" if h else None)
    for d in ev.get("origin_losses", []):                 # the pitchfork of the origin (hollow: its pair is not a mirror pair)
        if d["kind"] in ("pitchfork", "asymmetric pitchfork"):
            ax.plot([d["x"]], [y], "D", ms=4.5, mec="k", mew=0.9, mfc="k" if d["kind"] == "pitchfork" else "white")
    for x, _, _ in ev.get("transient_chaos", []):
        ax.barh(y + 0.32, step, left=x - step / 2, height=0.16, color=TRANSIENT, linewidth=0)
    if hopf:
        for v in ev.get("hopf_C+", []):
            ax.plot([v], [y + 0.25], "kv", ms=4)
        for v in ev.get("hopf_C-", []):
            ax.plot([v], [y - 0.25], "k^", ms=4)
    fl = ev.get("homoclinic") or []; blip = one_point_blips(fl)
    first = next((i for i in range(len(fl)) if i not in blip), None)
    for i, (x0, x1) in enumerate(fl):                  # every flip of the origin's branch: the first lasting one thick, the rest thin
        ax.plot([(x0 + x1) / 2] * 2, [y - 0.4, y + 0.4], color="#f1c40f", lw=2.4 if i == first else 0.9)


def one_point_blips(flips):
    """The flips that are half of a one-grid-point excursion (the branch flips and flips back at the next grid point): not the explosion."""
    out = set()
    for i in range(len(flips) - 1):
        if abs(flips[i][1] - flips[i + 1][0]) < 1e-9:
            out |= {i, i + 1}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--experiments", default="lorenz_full_observe_seed/seeds lorenz_full_observe_seed/seeds_random")
    ap.add_argument("--truth", default="lorenz_full_observe/truth"); args = ap.parse_args()
    runs = [(e, read_json(OUTPUTS / e / "metrics" / "seeds.json")) for e in args.experiments.split() if (OUTPUTS / e / "metrics" / "seeds.json").exists()]
    truth = read_json(OUTPUTS / args.truth / "metrics" / "events.json")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = [0.3 * (len(d["seeds"]) + 2) + 0.6 for _, d in runs]
    fig, axs = plt.subplots(len(runs), 2, figsize=(15, sum(hs) + 0.8), gridspec_kw={"width_ratios": [1.6, 1.0], "height_ratios": hs}, squeeze=False)
    for (exp, d), axes in zip(runs, axs):
        draw_run(axes, exp, d, truth)
    from matplotlib.patches import Patch
    hl = [(Patch(facecolor=c, hatch=h, edgecolor="white" if h else c), FIXED_NAMES[name]) for name, (c, h) in FIXED.items()]
    for lab, c in LABEL_COLOURS.items():
        if lab != "fixed point":
            axs[0, 0].plot([], [], "s", color=c, label=lab)
    axs[0, 0].plot([], [], "s", color="#e67e22", label="period-k"); axs[0, 0].plot([], [], "s", color=TRANSIENT, label="transient chaos (4000 tu test)")
    axs[0, 0].plot([], [], "D", ms=4.5, mec="k", mfc="k", label="pitchfork of the origin (hollow: not a mirror pair)")
    axs[0, 0].plot([], [], "kv", ms=4, label="Hopf of C+ (v) / C- (^)"); axs[0, 0].plot([], [], color="#f1c40f", lw=2.4, label="first lasting flip of the origin's branch (homoclinic explosion)")
    axs[0, 0].plot([], [], color="#f1c40f", lw=0.9, label="other flips")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend([p for p, _ in hl] + h, [n for _, n in hl] + l, fontsize=7.5, ncol=6, loc="lower center", **LEG)
    fig.suptitle(f"Fig. 1 over {len(runs[0][1]['seeds'])} reservoir seeds: rank-1 label of measure_point along the sweep", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.6 / (sum(hs) + 0.8), 1, 0.985)); out = figure_dir(Path(runs[0][0]).parent) / "routes.png"; fig.savefig(out, dpi=110); plt.close(fig); print("saved", out)
    return 0


def draw_run(axes, exp, d, truth):
    seeds = d["seeds"]; snap = read_json(OUTPUTS / exp / "metrics" / "config_snapshot.json")
    rnd = snap.get("methods", {}).get("line", {}).get("reservoir", {}).get("selection") == "random"; who = "random input layer (control)" if rnd else "analytic input layer"
    what = "A_0 of the seed, W_in dense random from the same seed (column norm 0.1)" if rnd else "A_0 of the seed, W_in its three eigenvectors (nothing else changes)"
    for ax, m in zip(axes, ("line", "gain")):
        rows = {r["seed"]: r for r in d["rows"] if r["method"] == m}
        xs = np.array(sorted({x for r in rows.values() for x, _ in r["events"]["labels"]})); step = float(np.min(np.diff(xs))) if xs.size > 1 else 1.0
        y = len(seeds)
        if m == "line":                               # the target along the same axis (its own, finer grid)
            tx = np.array([x for x, _ in truth["labels"]]); tstep = float(np.min(np.diff(tx))) if tx.size > 1 else step
            strip(ax, y, truth, tstep); ax.text(xs.min() - 0.02 * np.ptp(xs), y, "target", ha="right", va="center", fontsize=8)
        for i, s in enumerate(seeds):
            if s in rows:
                yy = len(seeds) - 1 - i; strip(ax, yy, rows[s]["events"], step)
                ax.text(xs.min() - 0.02 * np.ptp(xs), yy, f"seed {s}", ha="right", va="center", fontsize=8)
        if m == "line":
            for v in (10.0, 20.0):
                ax.axvline(v, color="k", lw=0.8)
            for v in RHO_EVENTS:
                ax.axvline(v, color="0.5", lw=0.6, ls="--")
            ax.set_xlabel("rho(s)"); ax.set_title(f"{who}: {what}\nline: the models at rho = 10 and 20 mixed; black = samples, dashed = target's homoclinic 13.93 / end of chaos 24.06 / Hopf 24.74", fontsize=8.5)
        else:
            ax.axvline(1.0, color="k", lw=0.8); ax.set_xlabel("eps"); ax.set_title(f"{who}\ngain: the rho = 20 model at feedback gain eps; black = eps 1", fontsize=8.5)
        ax.set_yticks([]); ax.set_xlim(xs.min() - 0.12 * np.ptp(xs), xs.max() + 0.01 * np.ptp(xs)); ax.set_ylim(-0.8, len(seeds) + 0.8)


if __name__ == "__main__":
    sys.exit(main())
