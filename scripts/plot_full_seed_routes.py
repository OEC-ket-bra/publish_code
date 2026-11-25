"""The routes of the ``lorenz_full_seeds`` runs (Fig. 1 over reservoir seeds) or of the ``lorenz_partial_seeds`` runs (Fig. 3: the
line alone, the class of each seed's route beside its number), one row of panels per run -- the analytic input layer (seeds) above
its control with a random input layer (seeds_random): for each method of the study (the line along rho, the gain along eps), one strip per seed of the
rank-1 label along the sweep, the target's strip on top of the line's; a fixed point is painted by its name (the origin, the mirror
pair C+-, other -- off the z axis with no mirror image, the C+- of a model that breaks x -> -x -- or on the z axis); marked on each
strip the pitchfork of the origin (diamond; hollow when its pair is not a mirror pair), the RC's Hopf points (C+ down-triangle, C- up-
triangle), every flip of the side the origin's unstable branch is captured on (thick: the first that is not a one-grid-point excursion,
read as the homoclinic explosion; Fig. 1 only -- the figures of Fig. 3 do not show the separatrix method's reading,
plot_style.SHOWS_SEPARATRIX). A run without committed tables is skipped.
    python scripts/plot_full_seed_routes.py [--experiments "lorenz_full_observe/seeds lorenz_full_observe/seeds_random"]
        [--truth lorenz_full_observe/truth]        (Fig. 3: the two runs and the truth of lorenz_partial_observe)
        ->  figures/<group>/seed_routes.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import (  # noqa: E402
    FIXED_NAMES,
    FIXED_STYLE,
    LABEL_COLOURS,
    LEG,
    OUTPUTS,
    SHOWS_SEPARATRIX,
    colour,
    figure_dir,
    read_json,
)

FIXED = FIXED_STYLE  # a fixed point by its name: colour, hatch (shared with the bands of the line figures)
RHO_EVENTS = (13.926, 24.06, 24.7368)  # the target: homoclinic explosion, end of chaos, Hopf of C+-


def strip(ax, y, ev, step, separatrix, hopf=True):
    names = {round(float(x), 6): c for x, c in ev.get("fixed_point_class", [])}
    for x, lab in ev["labels"]:
        c, h = colour(lab), None  # a label by its colour; a fixed point by its name, where the table has one
        if lab == "fixed point":
            c, h = FIXED.get(names.get(round(float(x), 6)), (c, h))
        ax.barh(y, step, left=x - step / 2, height=0.8, color=c, linewidth=0, hatch=h, edgecolor="white" if h else None)
    for d in ev.get("origin_losses", []):  # the pitchfork of the origin (hollow: its pair is not a mirror pair)
        if d["kind"] in ("pitchfork", "asymmetric pitchfork"):
            ax.plot(
                [d["x"]],
                [y],
                "D",
                ms=4.5,
                mec="k",
                mew=0.9,
                mfc={"pitchfork": "k", "asymmetric pitchfork": "white"}[d["kind"]],
            )
    if hopf:
        for v in ev.get("hopf_C+", []):
            ax.plot([v], [y + 0.25], "kv", ms=4)
        for v in ev.get("hopf_C-", []):
            ax.plot([v], [y - 0.25], "k^", ms=4)
    fl = (ev.get("homoclinic") or []) if separatrix else []
    blip = one_point_blips(fl)
    first = next((i for i in range(len(fl)) if i not in blip), None)
    for i, (x0, x1) in enumerate(fl):  # every flip of the origin's branch: the first lasting one thick, the rest thin
        ax.plot([(x0 + x1) / 2] * 2, [y - 0.4, y + 0.4], color="#f1c40f", lw=2.4 if i == first else 0.9)


def one_point_blips(flips):
    """The flips that are half of a one-grid-point excursion (the branch flips and flips back at the next grid point): not the explosion."""
    out = set()
    for i in range(len(flips) - 1):
        if abs(flips[i][1] - flips[i + 1][0]) < 1e-9:
            out |= {i, i + 1}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default="lorenz_full_observe/seeds lorenz_full_observe/seeds_random")
    ap.add_argument("--truth", default="lorenz_full_observe/truth")
    args = ap.parse_args()
    runs = [
        (e, read_json(OUTPUTS / e / "metrics" / "seeds.json"))
        for e in args.experiments.split()
        if (OUTPUTS / e / "metrics" / "seeds.json").exists()
    ]
    truth = read_json(OUTPUTS / args.truth / "metrics" / "events.json")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = [0.3 * (len(d["seeds"]) + 2) + 0.6 for _, d in runs]
    first = read_json(OUTPUTS / runs[0][0] / "metrics" / "config_snapshot.json")["config"]
    methods = list(first["methods"])
    separatrix = SHOWS_SEPARATRIX[first["kind"]]
    fig, axs = plt.subplots(
        len(runs),
        len(methods),
        figsize=(15 if len(methods) > 1 else 10, sum(hs) + 0.8),
        gridspec_kw={"width_ratios": [1.6, 1.0][: len(methods)], "height_ratios": hs},
        squeeze=False,
    )
    for (exp, d), axes in zip(runs, axs):
        draw_run(axes, exp, d, truth)
    from matplotlib.patches import Patch

    hl = [
        (Patch(facecolor=c, hatch=h, edgecolor="white" if h else c), FIXED_NAMES[name])
        for name, (c, h) in FIXED.items()
    ]
    for lab, c in LABEL_COLOURS.items():
        if lab != "fixed point":
            axs[0, 0].plot([], [], "s", color=c, label=lab)
    axs[0, 0].plot([], [], "s", color="#e67e22", label="period-k")
    axs[0, 0].plot([], [], "D", ms=4.5, mec="k", mfc="k", label="pitchfork of the origin (hollow: not a mirror pair)")
    axs[0, 0].plot([], [], "kv", ms=4, label="Hopf of C+ (v) / C- (^)")
    if separatrix:
        axs[0, 0].plot(
            [], [], color="#f1c40f", lw=2.4, label="first lasting flip of the origin's branch (homoclinic explosion)"
        )
        axs[0, 0].plot([], [], color="#f1c40f", lw=0.9, label="other flips")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend([p for p, _ in hl] + h, [n for _, n in hl] + l, fontsize=7.5, ncol=6, loc="lower center", **LEG)
    fig.suptitle(
        f"{len(runs[0][1]['seeds'])} reservoir seeds: rank-1 label of measure_point along the sweep",
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0.6 / (sum(hs) + 0.8), 1, 0.985))
    out = figure_dir(Path(runs[0][0]).parent) / "seed_routes.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("saved", out)
    return 0


def draw_run(axes, exp, d, truth):
    seeds = d["seeds"]
    snap = read_json(OUTPUTS / exp / "metrics" / "config_snapshot.json")
    separatrix = SHOWS_SEPARATRIX[snap["config"]["kind"]]
    rnd = snap["config"]["rc"]["reservoir"]["input_layer"] == "random"
    who = "random input layer (control)" if rnd else "analytic input layer"
    what = (
        "A_0 of the seed, W_in dense random from the same seed"
        if rnd
        else "A_0 of the seed, W_in from its eigenvectors"
    )
    for ax, m in zip(axes, snap["config"]["methods"]):
        train_points = [float(v) for v in snap["config"]["methods"][m]["train_points"]]
        rows = {r["seed"]: r for r in d["rows"] if r["method"] == m}
        xs = np.array(sorted({x for r in rows.values() for x, _ in r["events"]["labels"]}))
        step = float(np.min(np.diff(xs))) if xs.size > 1 else 1.0
        y = len(seeds)
        if m == "line":  # the target along the same axis (its own, finer grid)
            tx = np.array([x for x, _ in truth["labels"]])
            tstep = float(np.min(np.diff(tx))) if tx.size > 1 else step
            strip(ax, y, truth, tstep, separatrix)
            ax.text(xs.min() - 0.02 * np.ptp(xs), y, "target", ha="right", va="center", fontsize=8)
        for i, s in enumerate(seeds):
            if s in rows:
                yy = len(seeds) - 1 - i
                strip(ax, yy, rows[s]["events"], step, separatrix)
                cls = (
                    f" ({rows[s]['route']['class']})" if rows[s].get("route") else ""
                )  # Fig. 3: the class of the route
                ax.text(xs.min() - 0.02 * np.ptp(xs), yy, f"seed {s}{cls}", ha="right", va="center", fontsize=8)
        if m == "line":
            for v in train_points:
                ax.axvline(v, color="k", lw=0.8)
            for v in RHO_EVENTS:
                ax.axvline(v, color="0.5", lw=0.6, ls="--")
            ax.set_xlabel("rho(s)")
            ax.set_title(
                f"{who}: {what}\nline: the models at rho = {train_points[0]:g} and {train_points[1]:g} mixed; black = training points, dashed = target's homoclinic 13.93 / end of chaos 24.06 / Hopf 24.74",
                fontsize=8.5,
            )
        elif m == "gain":
            ax.axvline(1.0, color="k", lw=0.8)
            ax.set_xlabel("eps")
            ax.set_title(
                f"{who}\ngain: the rho = {train_points[0]:g} model at feedback gain eps; black = eps 1", fontsize=8.5
            )
        ax.set_yticks([])
        ax.set_xlim(xs.min() - 0.12 * np.ptp(xs), xs.max() + 0.01 * np.ptp(xs))
        ax.set_ylim(-0.8, len(seeds) + 0.8)


if __name__ == "__main__":
    sys.exit(main())
