"""The animations, from the committed tables and the orbits in the runs' raw/: each drawn by its script with its own settings and
written where the script puts it (figures/<group>/<run>.gif). The table below is the one place that lists them.

    python scripts/make_gifs.py [lorenz_full_observe/gain ...]        (all of them when none is named)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# the animations: (name = figures/<name>.gif, script, its arguments)
GIFS = (
    # Lorenz, fully observed: the line (the target laid under it) and the gain, each with its baseline (a random input layer)
    ("lorenz_full_observe/line", "gif_lorenz_route.py", ["--run", "lorenz_full_observe/line"]),
    ("lorenz_full_observe/line_random", "gif_lorenz_route.py", ["--run", "lorenz_full_observe/line_random"]),
    ("lorenz_full_observe/gain", "gif_lorenz_route.py", ["--run", "lorenz_full_observe/gain"]),
    ("lorenz_full_observe/gain_random", "gif_lorenz_route.py", ["--run", "lorenz_full_observe/gain_random"]),
    # Rossler, the line c = 5: the target, the RC and its baseline side by side
    ("rossler_full_observe/c_line", "gif_rossler_line.py", []),
    # Lorenz, x observed: the line (the target is that of lorenz_full_observe) and its baseline
    ("lorenz_partial_observe/line", "gif_lorenz_route.py", ["--run", "lorenz_partial_observe/line"]),
    ("lorenz_partial_observe/line_random", "gif_lorenz_route.py", ["--run", "lorenz_partial_observe/line_random"]),
)


def main() -> int:
    wanted = set(sys.argv[1:])
    unknown = wanted - {name for name, _, _ in GIFS}
    if unknown:
        raise SystemExit(
            f"no animation {', '.join(sorted(unknown))}; the animations are {', '.join(n for n, _, _ in GIFS)}"
        )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    for name, script, args in GIFS:
        if wanted and name not in wanted:
            continue
        cmd = [sys.executable, str(HERE / script), *args]
        print(f"{name}: {script} {' '.join(args)}", flush=True)
        subprocess.run(cmd, check=True, env=env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
