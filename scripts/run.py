"""Run one experiment from a configuration file: the DATA side only (no figure is drawn here).

    python scripts/run.py configs/<group>/<experiment>.json [<run>] [--smoke] [--workers N]

An experiment's JSON lists its runs; the run (which may be left out when there is one) is read together with data.json,
classifier.json and the RC file it names (rc.json unless it says otherwise) of the same directory (:func:`rcbif.io.load_run`). The
``kind`` names what runs it (the ``run`` module of the figure's package in src/rcbif/): ``lorenz_full``, ``lorenz_full_seeds`` and
``lorenz_full_branches`` (Fig. 1), ``rossler_plane``, ``rossler_sections``, ``rossler_curves`` and ``rossler_fixed_points`` (Fig. 2), ``lorenz_partial`` and
``lorenz_partial_seeds`` (Fig. 3). Outputs go to outputs/<group>/<run>/metrics/ (committed: the numbers the paper quotes) and
outputs/<group>/<run>/raw/ (not tracked: orbits); a seed study lays each seed out under outputs/<group>/<run>/s<kk>/ (not tracked).
``--smoke`` runs a handful of grid points / seeds into outputs/smoke/<group>/<run>/. ``--workers`` is the number of processes
(default: the machine's CPUs; the tables do not depend on it). BLAS runs single-threaded (set here, before NumPy is imported,
whatever the environment says): bit-for-bit reproduction needs it.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcbif import lorenz_full_observe, lorenz_partial_observe, rossler_full_observe  # noqa: E402
from rcbif.io import OutputDir, load_run  # noqa: E402

_GROUPS = (lorenz_full_observe.KINDS, rossler_full_observe.KINDS, lorenz_partial_observe.KINDS)
_NAMES = [name for kinds in _GROUPS for name in kinds]
if len(set(_NAMES)) != len(_NAMES):  # merged, a kind named by two groups would run only the last one's
    raise RuntimeError(f"two groups name the same kind: {sorted({n for n in _NAMES if _NAMES.count(n) > 1})}")
KINDS = {name: run for kinds in _GROUPS for name, run in kinds.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("run", nargs="?", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    try:
        cfg = load_run(args.config, args.run)
    except ValueError as e:  # the run is not named, or not in the file
        raise SystemExit(str(e)) from None
    workers = args.workers or os.cpu_count() or 1
    if cfg["kind"] not in KINDS:
        raise SystemExit(f"{args.config}: unknown kind {cfg['kind']!r}; the kinds are {', '.join(sorted(KINDS))}")
    name = ("smoke/" if args.smoke else "") + cfg["experiment"]
    out = OutputDir(name)
    print(f"experiment {name} ({cfg['kind']}) -> {out.root}", flush=True)
    KINDS[cfg["kind"]](cfg, out, max(1, workers), args.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
