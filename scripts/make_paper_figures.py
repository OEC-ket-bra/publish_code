"""The figures of the paper, from the committed tables: each one drawn by its figure script with the paper's settings and written to
figures/paper/fig<N>.png and .pdf. The table below is the one place that says which figure of the paper is which; the individual
figures and the animations stay where their scripts put them (figures/<group>/).

    python scripts/make_paper_figures.py [fig1 fig5 ...]        (all of them when none is named)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PAPER = REPO / "figures" / "paper"

# the paper's figures: (name, script, its arguments)
FIGURES = (
    # Sec. IV-A: Lorenz, method 1 (the line), with the training data and the RC's attractors at rho-hat = 24.4 and 28; no eigenvalues
    ("fig1", "plot_lorenz_route.py", ["--gain", "none", "--orbits", "24.4", "28", "--no-spectra"]),
    # Sec. IV-A: Lorenz, method 2 (the gain)
    ("fig2", "plot_lorenz_route.py", ["--line", "none"]),
    # Sec. IV-B: Rossler, the (a, c) plane
    ("fig3", "plot_rossler_plane.py", []),
    # Sec. IV-C: Lorenz observed through x, the line (the target is Fig. 1's)
    (
        "fig4",
        "plot_lorenz_route.py",
        [
            "--line",
            "lorenz_partial_observe/line",
            "--gain",
            "none",
            "--out",
            "lorenz_partial_observe",
            "--prefix",
            "fig3",
        ],
    ),
    # Appendix B: the separatrix method, the baseline's line (no eigenvalues), the trials
    ("fig5", "plot_lorenz_separatrix.py", []),
    ("fig6", "plot_lorenz_route.py", ["--line", "lorenz_full_observe/line_random", "--gain", "none", "--no-spectra"]),
    ("fig7", "plot_lorenz_seed_routes.py", []),
    # Appendix C: the Rossler training data, the baseline's plane (no corners)
    ("fig8", "plot_rossler_records.py", []),
    (
        "fig9",
        "plot_rossler_plane.py",
        [
            "--mixture",
            "rossler_full_observe/plane_mixture_random",
            "--sections-mixture",
            "rossler_full_observe/sections_plane_mixture_random",
            "--zh-truth",
            "none",
            "--zh-mixture",
            "none",
        ],
    ),
    # Appendix D: the training data of the Lorenz system observed through x
    ("fig10", "plot_lorenz_partial_records.py", []),
)


def main() -> int:
    wanted = set(sys.argv[1:])
    unknown = wanted - {name for name, _, _ in FIGURES}
    if unknown:
        raise SystemExit(
            f"no figure {', '.join(sorted(unknown))}; the figures are {', '.join(n for n, _, _ in FIGURES)}"
        )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    PAPER.mkdir(parents=True, exist_ok=True)
    for name, script, args in FIGURES:
        if wanted and name not in wanted:
            continue
        cmd = [sys.executable, str(HERE / script), *args, "--out-file", str(PAPER / name)]
        print(f"{name}: {script} {' '.join(args)}", flush=True)
        subprocess.run(cmd, check=True, env=env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
