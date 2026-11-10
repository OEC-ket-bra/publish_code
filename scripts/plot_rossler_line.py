"""The line of Fig. 2 (a horizontal line of the Rossler (a, c) plane, c fixed, a swept), from the committed metrics of the ``rossler_plane``
path runs of the target and of the mixture and of their ``rossler_sections`` runs:
    (a) the bifurcation diagram along a: x maxima of the rank-1 attractor (the target grey; the RC coloured by its label, its chaos by the
        kind of its Barrio section: spiral, screw, funnel); shaded where the line is outside the triangle
    (b) the three Lyapunov exponents of the rank-1 attractor: the RC's (colour and marker = exponent) and the target's (grey lines); symlog
    (c) the eigenvalues of the closed loop A + W_in W_out(a, c) along the line: the N - 3 that training leaves where A_0 has them (grey,
        spectrum.csv) and the three it moves, at every point of the line (colour = a), with the unit circle
    (d) the three moved eigenvalues enlarged (the complex pair, both members, and the real one), colour = a
For the control with a random input layer (``--model mixture_random``), which moves every eigenvalue: in (c) grey = the closed loop's
eigenvalues inside the disc of A_0 at the vertex models, colour = those outside that disc at every point, the disc dashed, and the
panel wide enough for all of them; (d) encloses every eigenvalue outside the disc.
    python scripts/plot_rossler_line.py [--line line_c4] [--group rossler_full_observe] [--truth-group <group of the target's runs>]
        [--model mixture | mixture_random]  ->  figures/<group>/<line>.png (mixture_random: <line>_random.png) and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rossler_plane import COLOURS  # noqa: E402
from plot_style import LE_STYLE, LEG, OUTPUTS, figure_dir, read_csv, read_json  # noqa: E402

KINDS = ("spiral", "screw", "funnel")


def colour(label, kind=None):
    if label == "chaotic":
        return COLOURS.get(f"chaotic: {kind}" if kind in KINDS else "chaotic: other", COLOURS.get("chaotic", "#c0392b"))
    return COLOURS.get(label, "#ff7f0e" if str(label).startswith("period") else "k")


def parse_complex(v):
    if v is None:
        return np.zeros(0, complex)
    if isinstance(v, (float, int, complex)):
        return np.array([complex(v)])
    return np.asarray(v, complex).ravel()  # read_csv has parsed the '|'-joined list


def load(group, line, model):
    base = OUTPUTS / group / f"{line}_{model}" / "metrics"
    sec = OUTPUTS / group / f"sections_{line}_{model}" / "metrics" / "sections.csv"
    rows = sorted(read_csv(base / "plane.csv"), key=lambda r: int(r["index"]))
    n = len(rows)
    maxima = {
        int(round(float(q["t"]) * (n - 1))): (np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0))
        for q in read_csv(base / "maxima.csv")
    }
    kinds = {int(r["index"]): r.get("kind_y") for r in read_csv(sec)} if sec.exists() else {}
    for k, r in enumerate(rows):
        r["xmax"] = maxima.get(k, np.zeros(0))
        r["kind"] = kinds.get(int(r["index"])) if r["label"] == "chaotic" else None
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", default="line_c4")
    ap.add_argument("--group", default="rossler_full_observe")
    ap.add_argument("--truth-group", default=None, help="the group of the target's runs (default: --group)")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--height", type=float, default=7.0)
    ap.add_argument(
        "--model", default="mixture", help="the RC's runs: <line>_<model> (mixture, or mixture_random for the control)"
    )
    args = ap.parse_args()
    T = load(args.truth_group or args.group, args.line, "truth")
    M = load(args.group, args.line, args.model)
    snap = read_json(OUTPUTS / args.group / f"{args.line}_{args.model}" / "metrics" / "config_snapshot.json")
    rsv = snap.get("reservoir", {})
    rnd = rsv.get("input_layer") == "random"
    a = np.array([r["a"] for r in M])
    c0 = float(M[0]["c"])
    h = 0.5 * (a[1] - a[0])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}
    )
    fig = plt.figure(figsize=(args.width, args.height))
    outer = fig.add_gridspec(2, 1, height_ratios=[2.9, 2.0], hspace=0.2)
    top = outer[0].subgridspec(2, 1, height_ratios=[1.6, 1.25], hspace=0.08)
    bottom = outer[1].subgridspec(1, 2, wspace=0.34)
    axa = fig.add_subplot(top[0])
    axb = fig.add_subplot(top[1], sharex=axa)
    axc = fig.add_subplot(bottom[0])
    axd = fig.add_subplot(bottom[1])
    # (a) the bifurcation diagram
    for r in T:
        if r["xmax"].size:
            axa.scatter(np.full(r["xmax"].size, r["a"]), r["xmax"], s=1.4, color="0.7", linewidths=0, rasterized=True)
    present = []
    for r in M:
        if r["xmax"].size:
            axa.scatter(
                np.full(r["xmax"].size, r["a"]) + 0.0007,
                r["xmax"],
                s=1.4,
                color=colour(r["label"], r["kind"]),
                linewidths=0,
                rasterized=True,
            )
            key = (r["label"], r["kind"] if r["kind"] in KINDS else None)
            if key not in present:
                present.append(key)
    ins = np.array([r.get("inside") is True for r in M])
    k = 0
    while k < len(a):
        if not ins[k]:
            j = k
            while j + 1 < len(a) and not ins[j + 1]:
                j += 1
            for ax in (axa, axb):
                ax.axvspan(a[k] - h, a[j] + h, color="0.93", lw=0, zorder=0)
            k = j + 1
        else:
            k += 1
    order = list(COLOURS)
    for lab, kind in sorted(
        (q for q in present if q[0] != "diverged"),
        key=lambda q: (order.index(q[0]) if q[0] in order else 99, KINDS.index(q[1]) if q[1] in KINDS else 9),
    ):
        axa.plot([], [], "s", color=colour(lab, kind), ms=4, label=f"RC: {lab}" + (f" ({kind})" if kind else ""))
    axa.scatter([], [], s=8, color="0.7", label="target")
    axa.fill_between([], [], color="0.93", label="outside the triangle")
    axa.legend(ncol=3, loc="upper left", bbox_to_anchor=(0.03, 1.0), **LEG)
    axa.set_ylabel("$x$ maxima")
    axa.text(0.005, 0.97, "(a)", transform=axa.transAxes, va="top", fontsize=9)
    ymax = max(float(np.max(r["xmax"])) for r in T + M if r["xmax"].size)
    axa.set_ylim(0.0, 1.32 * ymax)
    # (b) the three Lyapunov exponents
    for j, (col, mk, ls) in enumerate(LE_STYLE):
        tl = np.array(
            [
                (r["a"], r[f"lambda{j + 1}"])
                for r in T
                if r[f"lambda{j + 1}"] is not None and np.isfinite(r[f"lambda{j + 1}"])
            ]
        )
        axb.plot(tl[:, 0], tl[:, 1], ls, color="0.55", lw=1.0, label=f"target $\\lambda_{j + 1}$")
        ml = np.array(
            [
                (r["a"], r[f"lambda{j + 1}"])
                for r in M
                if r[f"lambda{j + 1}"] is not None and np.isfinite(r[f"lambda{j + 1}"])
            ]
        )
        axb.plot(ml[:, 0], ml[:, 1], mk, color=col, ms=2.0, mew=0.3, label=f"RC $\\lambda_{j + 1}$")
    axb.set_yscale("symlog", linthresh=0.1, linscale=1.5)
    axb.set_ylim(-6.0, 0.4)
    axb.set_yticks([-5, -1, -0.1, 0, 0.1])
    axb.set_yticklabels(["$-5$", "$-1$", "$-0.1$", "0", "0.1"])
    axb.axhline(0.0, color="0.85", lw=0.5, zorder=0)
    axb.set_ylabel("Lyapunov exponents")
    axb.legend(ncol=3, loc="upper left", bbox_to_anchor=(0.035, 1.0), **LEG)
    axb.text(0.005, 0.97, "(b)", transform=axb.transAxes, va="top", fontsize=9)
    axb.set_xlabel(f"$a$ (the line $c$ = {c0:g})")
    plt.setp(axa.get_xticklabels(), visible=False)
    axa.set_xlim(a.min() - 0.004, a.max() + 0.004)
    # (c) the closed loop's spectrum along the line; (d) the moved eigenvalues enlarged
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(a.min(), a.max())
    spec = OUTPUTS / args.group / f"{args.line}_{args.model}" / "metrics" / "spectrum.csv"
    fixed = (
        np.array([complex(r["re"], r["im"]) for r in read_csv(spec) if not r["moved_by_training"]])
        if spec.exists()
        else np.zeros(0, complex)
    )
    mov = [(r["a"], parse_complex(r.get("moving_eigs"))) for r in M]
    alla = np.concatenate([np.full(e.size, x) for x, e in mov])
    alle = np.concatenate([e for _, e in mov])
    th = np.linspace(0.0, 2.0 * np.pi, 720)
    for ax in (axc, axd):
        ax.plot(np.cos(th), np.sin(th), color="0.6", lw=0.6, label="unit circle")
    if rnd:
        sr = float(rsv.get("spectral_radius", 0.0))
        axc.plot(
            sr * np.cos(th), sr * np.sin(th), color="0.3", lw=0.6, ls="--", label=f"disc of $A_0$ ($|\\mu|$ = {sr:g})"
        )
    axc.scatter(
        fixed.real,
        fixed.imag,
        s=2.5,
        color="0.4",
        linewidths=0,
        label="inside the disc ($W_{\\rm cl}$ at the vertices)" if rnd else f"{fixed.size} not moved by training",
    )
    axc.scatter(
        alle.real,
        alle.imag,
        c=cmap(norm(alla)),
        s=5,
        linewidths=0,
        label="outside the disc" if rnd else "the 3 moved by training",
    )
    R = max(1.12, float(np.max(np.abs(alle))) + 0.06)  # every moved eigenvalue inside the panel (as in Fig. 1)
    axc.set_aspect("equal")
    axc.set_xlim(-R, R)
    axc.set_ylim(-R, R)
    axc.set_xlabel("Re", labelpad=1)
    axc.set_ylabel("Im")
    axc.legend(loc="lower left", **LEG)
    axc.text(0.02, 0.97, "(c)", transform=axc.transAxes, va="top", fontsize=9)
    axd.scatter(
        alle.real, alle.imag, c=cmap(norm(alla)), s=4, linewidths=0
    )  # every moved eigenvalue, both members of a pair
    pr = 0.06 * (np.ptp(alle.real) + 1e-6)
    pi = 0.12 * (np.ptp(alle.imag) + 1e-6)
    axd.set_xlim(float(alle.real.min()) - pr, float(alle.real.max()) + pr)
    axd.set_ylim(float(alle.imag.min()) - pi, float(alle.imag.max()) + pi)
    axd.ticklabel_format(useOffset=False)
    axd.tick_params(labelsize=6.5)
    axd.set_xlabel("Re", labelpad=1)
    axd.set_ylabel("Im")
    axd.legend(loc="lower left", **LEG)
    axd.text(0.02, 0.97, "(d)", transform=axd.transAxes, va="top", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axd, fraction=0.05, pad=0.03)
    cb.set_label("$a$", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    if rnd:
        axa.set_title(
            f"control: random input layer (W_in dense uniform, column norm {rsv.get('input_scale'):g})", fontsize=8.5
        )
    out = figure_dir(args.group)
    name = args.line + ("_random" if args.model.endswith("_random") else "")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / f"{name}.png", "| triangle", snap["config"]["triangle"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
