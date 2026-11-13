"""Configuration files and their grids, output directories and their tables, and provenance (config snapshot + git commit)."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"


def load_run(path: str | Path, run: str | None = None) -> dict:
    """The configuration of one run: the experiment's JSON ``path`` with the entry ``run`` of its ``runs`` merged in (``run`` may
    be left out when there is one), and, from the same directory, data.json, classifier.json and the RC file the run names
    (``"rc"``, rc.json unless it says otherwise). The run's output is ``<directory>/<run>`` under outputs/."""
    path = Path(path)
    exp = json.loads(path.read_text(encoding="utf-8"))
    runs = exp.pop("runs")
    if run is None:
        if len(runs) != 1:
            raise SystemExit(f"{path}: name the run, one of {', '.join(runs)}")
        run = next(iter(runs))
    if run not in runs:
        raise SystemExit(f"{path}: no run {run!r}; the runs are {', '.join(runs)}")
    spec = dict(runs[run])
    rc_file = spec.pop("rc", "rc.json")
    cfg = {"experiment": f"{path.parent.name}/{run}", "run": run, **exp, **spec, **load_group(path.parent, rc_file)}
    cfg["_path"] = str(path)
    return cfg


def load_group(directory: str | Path, rc_file: str | None = "rc.json") -> dict:
    """The configs an experiment directory shares: ``data`` (data.json), ``rc`` (the RC file ``rc_file``; none if None) and
    ``classifier`` (classifier.json)."""
    d = Path(directory)
    cfg = {"data": json.loads((d / "data.json").read_text(encoding="utf-8"))}
    if rc_file is not None:
        cfg["rc_file"] = rc_file
        cfg["rc"] = json.loads((d / rc_file).read_text(encoding="utf-8"))
    cfg["classifier"] = json.loads((d / "classifier.json").read_text(encoding="utf-8"))
    return cfg


def make_grid(lo, hi, step):
    """The grid of a configuration: lo, lo + step, ... up to hi (included), rounded to 6 decimals."""
    return np.round(np.arange(lo, hi + 1e-9, step), 6)


def unit_crossings(points, step):
    """Where a modulus crosses 1 along a grid: ``points`` are (x, modulus) at the grid points where it is known, in increasing
    x. A crossing is read only between two neighbouring grid points (less than 1.5 ``step`` apart), by linear interpolation --
    never across a grid point where the modulus is not known."""
    return [
        x0 + (1.0 - m0) * (x1 - x0) / (m1 - m0)
        for (x0, m0), (x1, m1) in zip(points[:-1], points[1:])
        if (m0 - 1.0) * (m1 - 1.0) < 0 and x1 - x0 < 1.5 * step
    ]


def environment() -> dict:
    """The versions and the machine the numbers were produced with (the integrator is SciPy's, the arithmetic NumPy's): Python,
    NumPy, SciPy, the platform, the CPU, the BLAS NumPy was built against and, when ``threadpoolctl`` is installed, the BLAS
    kernel and the number of threads actually in use. Bit-for-bit agreement needs the same BLAS kernel and one thread."""
    import platform

    import scipy

    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "cpu": platform.processor(),
    }
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        env["blas"] = f"{blas.get('name')} {blas.get('version')}"
    except Exception:  # noqa: BLE001
        env["blas"] = "unknown"
    try:
        from threadpoolctl import threadpool_info

        env["blas_runtime"] = [
            {k: d.get(k) for k in ("internal_api", "version", "architecture", "num_threads")}
            for d in threadpool_info()
            if d.get("user_api") == "blas"
        ]
    except Exception:  # noqa: BLE001
        pass
    return env


def git_commit_hash() -> str:
    """HEAD, with ``-dirty`` if the code or the configs differ from it. ``outputs/`` is left out of the check:
    it holds what the runs produce, not what produces them (a queue of experiments rewrites it as it goes)."""
    try:
        h = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", ".", ":(exclude)outputs"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def git_trees() -> dict:
    """The git hashes, at HEAD, of what produces the tables: the trees of ``src`` and ``configs`` and the blob of ``scripts/run.py``
    (the figure scripts are left out). They name the code by its content, so a copy of the repository with another history (the
    same files, other commits) can still be checked against the tables."""
    out = {}
    for d in ("src", "configs", "scripts/run.py"):
        try:
            out[d] = subprocess.run(
                ["git", "rev-parse", f"HEAD:{d}"], cwd=REPO, capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            out[d] = "unknown"
    return out


class OutputDir:
    """``outputs/<group>/<run>/`` with ``metrics/`` (committed) and ``raw/`` (not tracked); ``experiment`` is the relative
    path ``<group>/<run>`` (``smoke/...``, ``inspect/...`` and the seeds of a seed study, ``<group>/<run>/s<kk>/...``, are not committed). The commit is read
    when the directory is opened -- at the start of the run, before anything is written or edited meanwhile."""

    def __init__(self, experiment: str):
        self.commit = git_commit_hash()
        self.trees = git_trees()
        self.name = str(experiment).strip("/")
        self.root = OUTPUTS / self.name
        self.metrics = self.root / "metrics"
        self.raw = self.root / "raw"
        self.metrics.mkdir(parents=True, exist_ok=True)
        self.raw.mkdir(parents=True, exist_ok=True)

    def write_csv(self, name: str, rows: list[dict]) -> Path:
        path = self.metrics / name
        if not rows:
            path.write_text("", encoding="utf-8")
            return path
        columns: list[str] = []
        for r in rows:
            for k in r:
                if k not in columns:
                    columns.append(k)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: _cell(v) for k, v in r.items()})
        return path

    def write_json(self, name: str, payload: dict, raw: bool = False) -> Path:
        """Into ``metrics/`` (indented), or with ``raw=True`` into ``raw/`` (compact: the heavy detail that is not tracked)."""
        path = (self.raw if raw else self.metrics) / name
        path.write_text(json.dumps(payload, indent=None if raw else 2, default=_jsonable), encoding="utf-8")
        return path

    def snapshot(self, config: dict, extra: dict | None = None) -> Path:
        """``config_snapshot.json``: the configuration, its file (relative to the repository), the git commit and trees the run
        started at, the environment, and what the run adds (``extra``)."""
        path = config.get("_path")
        if path is not None:
            try:
                path = Path(path).resolve().relative_to(REPO).as_posix()
            except ValueError:
                path = Path(path).name
        payload = {
            "config": {k: v for k, v in config.items() if not k.startswith("_")},
            "config_file": path,
            "git_commit": self.commit,
            "git_trees": self.trees,
            "environment": environment(),
        }
        payload.update(extra or {})
        return self.write_json("config_snapshot.json", payload)


def read_csv(path) -> list[dict]:
    """The rows of a table written by :meth:`OutputDir.write_csv`, as dicts: numbers as floats, '|'-joined lists as arrays,
    'True' / 'False' as bools, '' as None."""
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: _parse(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, float) and not np.isfinite(v):
        return "nan" if np.isnan(v) else ("inf" if v > 0 else "-inf")
    if isinstance(v, (list, tuple, np.ndarray)):
        return "|".join(str(_cell(x)) for x in np.asarray(v).ravel())
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, complex):
        return f"{v.real:.10g}{v.imag:+.10g}j"
    return v


def _parse(v):
    """A cell of :func:`_cell` read back."""
    if v is None or v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    if "|" in v:
        parts = v.split("|")
        return (
            np.array([complex(x) for x in parts])
            if any(x.endswith("j") for x in parts)
            else np.array([float(x) for x in parts])
        )
    try:
        return float(v)
    except ValueError:
        try:
            return complex(v) if v.endswith("j") else v
        except ValueError:
            return v


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, complex):
        return {"re": v.real, "im": v.imag}
    return str(v)
