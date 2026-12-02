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
    # Sec. IV-A: Lorenz, method 1 (the line), with the training data and the RC's attractors at rho-hat = 24.4 and 28; no eigenvalues;
    # wider than the others (it spans the two columns), so that its legends run on one line each
    ("fig1", "plot_lorenz_route.py", ["--gain", "none", "--orbits", "24.4", "28", "--no-spectra", "--width", "9.5"]),
    # Sec. IV-A: Lorenz, method 2 (the gain)
    ("fig2", "plot_lorenz_route.py", ["--line", "none"]),
    # Sec. IV-B: Rossler, the (a, c) planes: the target's and the RC's with their corners, the baseline's, and two return maps
    ("fig3", "plot_rossler_plane.py", []),
    # Sec. IV-C: Lorenz observed through x, the line (the target is Fig. 1's); no eigenvalues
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
            "--no-spectra",
        ],
    ),
    # Appendix B: the separatrix method; the baseline of method 1 (no eigenvalues, as Fig. 1); the reference of method 2 (the
    # Lorenz system at rho = 20 plus kappa E along eps, drawn as Fig. 2 is, without eigenvalues); the trials (method 2's baseline is
    # shown there only)
    ("fig5", "plot_lorenz_separatrix.py", []),
    ("fig6", "plot_lorenz_route.py", ["--line", "lorenz_full_observe/line_random", "--gain", "none", "--no-spectra"]),
    (
        "fig7",
        "plot_lorenz_route.py",
        ["--line", "none", "--gain", "none", "--reference", "lorenz_full_observe/gain_reference", "--no-spectra"],
    ),
    ("fig8", "plot_lorenz_seed_routes.py", []),
    # Appendix C: the Rossler training data (the baseline's plane is in Fig. 3)
    ("fig9", "plot_rossler_records.py", []),
    # Appendix D: the training data of the Lorenz system observed through x, and its trials
    ("fig10", "plot_lorenz_partial_records.py", []),
    (
        "fig11",
        "plot_lorenz_seed_routes.py",
        ["--experiments", "lorenz_partial_observe/seeds lorenz_partial_observe/seeds_random"],
    ),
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
