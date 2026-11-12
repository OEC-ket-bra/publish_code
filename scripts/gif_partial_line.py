"""The animated sweep of a ``pair`` run, one frame per grid point, from the committed metrics and the orbits in raw/:
top left   delay coordinates (x(t), x(t - tau), x(t - 2 tau)), tau = 5 dt: the target at rho(s) (grey), the RC from its 4 starts
           coloured by label, the RC's fixed points standing for C+ and C- at (x, x, x) (filled = stable, hollow = unstable)
top right  the root locus over the whole sweep (colour = rho(s)), the present eigenvalues ringed
middle     |x| maxima on the invariant set each start reaches, the target's (grey), the RC's C+-, the training points, the events, the cursor
bottom     the first three Lyapunov exponents of the 4 starts and the target's three (grey lines), the cursor; symlog axis
python scripts/gif_partial_line.py [--experiment lorenz_partial_observe/pair] [--frames "28 23"] [--dpi 80]
    -> figures/<experiment>/sweep.gif, or one png per value of --frames
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_partial_line import RHO_ATTR, RHO_HOPF, c_pm_rows  # noqa: E402
from plot_style import LE_STYLE, OUTPUTS, colour, figure_dir, read_csv, read_json  # noqa: E402

TAU = 5
DT = 0.02
LIM = (-25.0, 25.0)
RHO_HOM = 13.926


def delay(x, tau):
    x = np.asarray(x, float).ravel()
    return x[2 * tau :], x[tau:-tau], x[: -2 * tau]


def load(experiment):
    m = OUTPUTS / experiment / "metrics"
    ev = read_json(m / "events.json")
    z = np.load(OUTPUTS / experiment / "raw" / "sweep.npz")
    atts = read_csv(m / "attractors.csv")
    fps = read_csv(m / "fixed_points.csv")
    locus = read_csv(m / "root_locus.csv")
    maxima = read_csv(m / "maxima.csv")
    truth = read_csv(m / "truth.csv")
    rhos = z["rhos"]
    rows = []
    for i, rho in enumerate(rhos):
        pp = sorted([a for a in atts if a["rho"] == rho], key=lambda a: a["rank"])[:2]
        tr = next(t for t in truth if t["rho"] == rho)
        tails = [z[f"tail_{i}_{k}"] for k in range(len(pp)) if f"tail_{i}_{k}" in z]
        rows.append(
            {
                "rho": float(rho),
                "labels": [a["label"] for a in pp],
                "les": np.array(
                    [[a[f"le{j + 1}"] if a[f"le{j + 1}"] is not None else np.nan for j in range(3)] for a in pp]
                ).reshape(-1, 3),
                "outs": (np.column_stack(tails) if tails else np.zeros((0, 0))),
                "truth_x": z[f"truth_x_{i}"],
                "truth_kind": tr["kind"],
                "truth_les": [tr[f"le{j + 1}"] for j in range(3)],
                "xmax": {
                    q["source"]: (np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0))
                    for q in maxima
                    if q["rho"] == rho
                },
                "fps": [f for f in fps if f["rho"] == rho],
                "me": np.array([complex(q["re"], q["im"]) for q in locus if q["rho"] == rho]),
            }
        )
    return ev, rows


def draw(ev, rows, i):
    import matplotlib.pyplot as plt

    rA, rB = ev["train_points"]
    r = rows[i]
    grid = np.array([q["rho"] for q in rows])
    cmap = plt.get_cmap("viridis")
    cn = lambda v: (v - grid.min()) / max(np.ptp(grid), 1e-9)  # noqa: E731
    hopf = sorted(ev["hopf_C+"] + ev["hopf_C-"])
    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.6, 1.5, 1.0], width_ratios=[1.5, 1])
    ax3 = fig.add_subplot(gs[0, 0], projection="3d")
    axr = fig.add_subplot(gs[0, 1])
    axa = fig.add_subplot(gs[1, :])
    axc = fig.add_subplot(gs[2, :], sharex=axa)
    seen = set()
    for k, lab in enumerate(r["labels"]):
        x = r["outs"][:, k]
        if not np.all(np.isfinite(x)):
            continue
        X, Y, Z = delay(x, TAU)
        ax3.plot(
            X,
            Y,
            Z,
            lw=0.5,
            color=colour(lab),
            alpha=0.9 if k == 0 else 0.4,
            label=None if lab in seen else f"RC rank {k + 1}: {lab}",
        )
        seen.add(lab)
    X, Y, Z = delay(r["truth_x"], TAU)
    ax3.plot(X, Y, Z, lw=0.45, color="0.3", alpha=0.65, label=f"truth ({r['truth_kind']})")
    for x, st in c_pm_rows(r["fps"], r["rho"]):
        ax3.plot([x], [x], [x], "o", color="k", mfc="k" if st else "none", mew=1.5, ms=8)
    ax3.plot([], [], "ko", mfc="k", ms=8, label="RC's $C_\\pm$: stable")
    ax3.plot([], [], "ko", mfc="none", mew=1.5, ms=8, label="RC's $C_\\pm$: unstable")
    ax3.set_xlim(*LIM)
    ax3.set_ylim(*LIM)
    ax3.set_zlim(*LIM)
    ax3.view_init(elev=22, azim=-55)
    ax3.set_xlabel("x(t)")
    ax3.set_ylabel(f"x(t - {TAU} dt)")
    ax3.set_zlabel(f"x(t - {2 * TAU} dt)")
    ax3.legend(fontsize=7, loc="upper left")
    ax3.set_title(
        f"delay coordinates (tau = {TAU} dt = {TAU * DT:g} tu) at rho(s) = {r['rho']:.2f}; attractors (rank order): {', '.join(r['labels']) or 'none'}",
        fontsize=9,
    )
    th_ = np.linspace(0, 2 * np.pi, 300)
    axr.plot(np.cos(th_), np.sin(th_), color="0.8", lw=0.6)
    for q in rows:
        axr.plot(q["me"].real, q["me"].imag, ".", color=cmap(cn(q["rho"])), ms=4, alpha=0.8)
    axr.plot(r["me"].real, r["me"].imag, "o", color="k", mfc="none", mew=1.8, ms=11, label="RC now")
    me_all = np.concatenate([q["me"] for q in rows])
    axr.set_xlim(min(0.55, me_all.real.min() - 0.05), max(1.5, me_all.real.max() + 0.05))
    axr.set_ylim(min(-0.45, me_all.imag.min() - 0.05), max(0.45, me_all.imag.max() + 0.05))
    axr.set_aspect("equal")
    axr.set_xlabel("Re")
    axr.set_ylabel("Im")
    axr.legend(fontsize=7, loc="upper left")
    axr.set_title(
        f"root locus: moving eigenvalues of A + W_in W_out(s) (colour: rho(s) {grid.min():g} -> {grid.max():g});\nnow |lambda| = {', '.join(f'{abs(v):.3f}' for v in r['me'])}",
        fontsize=9,
    )
    for q in rows:
        rho = q["rho"]
        tz = q["xmax"].get("truth", np.zeros(0))
        axa.scatter(
            np.full(tz.size, rho), tz, s=1.5 if tz.size > 1 else 28, color="0.75", linewidths=0, rasterized=True
        )
        for k, lab in enumerate(q["labels"]):
            v = q["xmax"].get(f"rank{k + 1}", np.zeros(0))
            if v.size:
                axa.scatter(
                    np.full(v.size, rho) + 0.08 * k,
                    v,
                    s=2.5,
                    color=colour(lab),
                    alpha=1.0 if k == 0 else 0.35,
                    linewidths=0,
                    rasterized=True,
                )
        for x, st in c_pm_rows(q["fps"], rho):
            axa.plot(rho, abs(x), "o", color="k", mfc="k" if st else "none", ms=3)
    for v in (rA, rB):
        axa.axvline(v, color="k", lw=1.0)
    for v in (RHO_HOM, RHO_ATTR, RHO_HOPF):
        axa.axvline(v, color="0.5", lw=0.6, ls="--")
    for v in ([ev["end_of_chaos"]] if ev["end_of_chaos"] is not None else []) + hopf:
        axa.axvline(v, color="#1f4e9c", lw=0.6, ls=":")
    for lab in ("chaotic", "fixed point", "diverged", "saturated", "unresolved", "torus"):
        axa.plot([], [], "s", color=colour(lab), label=lab)
    axa.plot([], [], "s", color="#e67e22", label="period-k")
    axa.plot([], [], "ko", mfc="k", ms=3, label="RC's C+- stable (|x|)")
    axa.plot([], [], "ko", mfc="none", ms=3, label="RC's C+- unstable")
    axa.scatter([], [], s=6, color="0.75", label="truth: |x| maxima")
    axa.plot(
        [],
        [],
        color="#1f4e9c",
        lw=0.6,
        ls=":",
        label=f"RC: end of chaos {ev['end_of_chaos']}, Hopf {', '.join(f'{v:.2f}' for v in hopf) or 'none'}",
    )
    axa.legend(fontsize=7, ncol=5, loc="upper left")
    axa.set_ylabel("|x| maxima on the attractors\n(rank 1 solid, rank 2 light)")
    axa.set_ylim(0, 40)
    axa.set_title(
        "the RC along rho(s) = rho_A + s (rho_B - rho_A): black lines = the two training points, dashed = truth's homoclinic 13.93 / end of chaos 24.06 / Hopf 24.74, thick line = rho(s) now",
        fontsize=9,
    )
    for j, (c, mk, ls) in enumerate(LE_STYLE):
        tl = [
            (q["rho"], q["truth_les"][j])
            for q in rows
            if q["truth_les"][j] is not None and np.isfinite(q["truth_les"][j])
        ]
        axc.plot([v[0] for v in tl], [v[1] for v in tl], ls, color="0.6", lw=1.2, label=f"truth lambda_{j + 1}")
        for q in rows:
            for k in range(q["les"].shape[0]):
                if np.isfinite(q["les"][k, j]):
                    axc.plot(
                        q["rho"] + 0.08 * k,
                        q["les"][k, j],
                        mk,
                        color=c,
                        ms=3.5,
                        mew=0.6,
                        mfc=c,
                        alpha=0.9 if k == 0 else 0.35,
                    )
        axc.plot([], [], mk, color=c, ms=5, label=f"RC lambda_{j + 1}")
    axc.set_yscale("symlog", linthresh=1.0, linscale=1.2)
    axc.set_ylim(-40, 2.5)
    axc.set_yticks([-30, -10, -3, -1, 0, 1, 2])
    axc.set_ylabel("Lyapunov exponents\n(linear within +-1, log beyond)")
    axc.legend(fontsize=7, ncol=3, loc="upper left", bbox_to_anchor=(0.0, 0.47))
    axc.set_xlabel("rho(s)")
    for ax in (axa, axc):
        ax.axvline(r["rho"], color="k", lw=2.5, alpha=0.5)
    plt.setp(axa.get_xticklabels(), visible=False)
    axa.set_xlim(grid.min() - 0.5, grid.max() + 0.5)
    fig.suptitle(
        f"pair ({rA:g}, {rB:g}), model mixing: rho(s) = {r['rho']:5.2f} (s = {(r['rho'] - rA) / (rB - rA):+.2f}); RC's Hopf at {', '.join(f'{v:.2f}' for v in hopf) or 'none'} (truth 24.74)",
        fontsize=10,
    )
    fig.tight_layout()
    return fig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="lorenz_partial_observe/pair")
    ap.add_argument("--frames", default="", help="space-separated rho(s) values: save those frames as png and no gif")
    ap.add_argument("--dpi", type=int, default=80)
    args = ap.parse_args()
    ev, rows = load(args.experiment)
    grid = np.array([q["rho"] for q in rows])
    out = figure_dir(args.experiment)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.frames:
        for v in (float(s) for s in args.frames.split()):
            i = int(np.argmin(np.abs(grid - v)))
            fig = draw(ev, rows, i)
            fn = out / f"sweep_rho{grid[i]:g}.png"
            fig.savefig(fn, dpi=args.dpi)
            plt.close(fig)
            print("saved", fn)
        return 0
    from PIL import Image

    frames = []
    for i in range(len(rows)):
        fig = draw(ev, rows, i)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=args.dpi)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    fn = out / "sweep.gif"
    frames[0].save(fn, save_all=True, append_images=frames[1:], duration=180, loop=0)
    print("saved", fn, len(frames), "frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
