"""Configuration files, output directories, and provenance (config snapshot + git commit)."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"


def load_config(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg["_path"] = str(path)
    return cfg


def environment() -> dict:
    """The versions the numbers were produced with (the integrator is SciPy's, the arithmetic NumPy's)."""
    import platform
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform()}


def git_commit_hash() -> str:
    """HEAD, with ``-dirty`` if the code or the configs differ from it. ``outputs/`` is left out of the check:
    it holds what the runs produce, not what produces them (a queue of experiments rewrites it as it goes)."""
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                           check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":(exclude)outputs"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:                                                  # noqa: BLE001
        return "unknown"


class OutputDir:
    """``outputs/<group>/<run>/`` with ``metrics/`` (committed) and ``raw/`` (not tracked); ``experiment`` is the relative
    path ``<group>/<run>`` (``smoke/...``, ``inspect/...`` and ``<group>_seed/s<kk>/...`` are not committed). The commit is read
    when the directory is opened -- at the start of the run, before anything is written or edited meanwhile."""

    def __init__(self, experiment: str):
        self.commit = git_commit_hash()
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

    def write_npz(self, name: str, **arrays) -> Path:
        path = self.raw / name
        np.savez_compressed(path, **arrays)
        return path

    def snapshot(self, config: dict, extra: dict | None = None) -> Path:
        payload = {"config": {k: v for k, v in config.items() if not k.startswith("_")},
                   "config_file": config.get("_path"), "git_commit": self.commit,
                   "environment": environment()}
        payload.update(extra or {})
        return self.write_json("config_snapshot.json", payload)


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


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, complex):
        return {"re": v.real, "im": v.imag}
    return str(v)
