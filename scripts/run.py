"""Run one experiment from a configuration file: the DATA side only (no figure is drawn here).

    python scripts/run.py configs/<group>/<experiment>.json [<run>] [--smoke] [--workers N] [--seed S] [--input-scale G]

An experiment's JSON lists its runs; the run (which may be left out when there is one) is read together with data.json,
classifier.json and the RC file it names (rc.json unless it says otherwise) of the same directory (:func:`rcbif.io.load_run`). The
``kind`` names what runs it (:mod:`rcbif.experiments`): ``lorenz_full`` and ``lorenz_full_seeds`` (Fig. 1), ``rossler_plane``,
``rossler_sections``, ``rossler_curves`` and ``rossler_fixed_points`` (Fig. 2), ``pair`` and ``seeds`` (Fig. 3). Outputs go to
outputs/<group>/<run>/metrics/ (committed: the numbers the paper quotes) and outputs/<group>/<run>/raw/ (not tracked: reservoir,
readouts, orbits); a seed study lays each seed out under outputs/<group>/<run>/s<kk>/ (not tracked). ``--smoke`` runs a handful of
grid points / seeds into outputs/smoke/<group>/<run>/; ``--seed`` and ``--input-scale`` (the reservoir seed, the reservoir's
input_scale) into outputs/inspect/. ``--workers`` is the number of processes (default: the machine's CPUs; the tables do not depend
on it). BLAS runs single-threaded (set here, before NumPy is imported): bit-for-bit reproduction needs it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcbif.experiments import KINDS  # noqa: E402
from rcbif.io import OutputDir, load_config, load_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("run", nargs="?", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="override the reservoir seed (output: inspect/<group>/<run>_s<kk>; for inspecting one seed)",
    )
    ap.add_argument(
        "--input-scale",
        type=float,
        default=None,
        help="override the reservoir's input_scale (output: inspect/<group>/<run>_in<scale>)",
    )
    args = ap.parse_args()
    if "runs" in json.loads(Path(args.config).read_text(encoding="utf-8")):
        cfg = load_run(args.config, args.run)
        reservoir = cfg.get("rc", {}).get("reservoir")
        workers = args.workers or os.cpu_count() or 1
    else:  # a configuration of the former layout (one file per run)
        cfg = load_config(args.config)
        reservoir = cfg.get("reservoir")
        workers = args.workers or int(cfg.get("workers", 1))
    name = cfg["experiment"]
    if args.seed is not None:
        reservoir["seed"] = int(args.seed)
        name += f"_s{args.seed:02d}"
    if args.input_scale is not None:
        reservoir["input_scale"] = float(args.input_scale)
        name += f"_in{args.input_scale:g}"
    name = (
        "smoke/" if args.smoke else "inspect/" if (args.seed is not None or args.input_scale is not None) else ""
    ) + name
    out = OutputDir(name)
    print(f"experiment {name} ({cfg['kind']}) -> {out.root}", flush=True)
    KINDS[cfg["kind"]](cfg, out, max(1, workers), args.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
