"""What goes into a run and what comes out of it: the configuration files and their grids, the output directories and their
tables (how a cell is written and read back), the snapshot of the configuration a run was made with."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"


def load_run(path: str | Path, run: str | None = None) -> dict:
    """The configuration of one run: the experiment's JSON ``path`` with the entry ``run`` of its ``runs`` merged in (``run`` may
    be left out when there is one), and, from the same directory, data.json, classifier.json and the RC file the run names
    (``"rc"``, rc.json unless it says otherwise). The run's output is ``<directory>/<run>`` under outputs/. A ValueError when
    the run is not named and the file has several, or the file has no such run."""
    path = Path(path)
    exp = json.loads(path.read_text(encoding="utf-8"))
    runs = exp.pop("runs")
    if run is None:
        if len(runs) != 1:
            raise ValueError(f"{path}: name the run, one of {', '.join(runs)}")
        run = next(iter(runs))
    if run not in runs:
        raise ValueError(f"{path}: no run {run!r}; the runs are {', '.join(runs)}")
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


class OutputDir:
    """``outputs/<group>/<run>/`` with ``metrics/`` (committed) and ``raw/`` (not tracked); ``experiment`` is the relative
    path ``<group>/<run>`` (``smoke/...`` and the seeds of a seed study, ``<group>/<run>/s<kk>/...``, are not committed)."""

    def __init__(self, experiment: str):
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

    def write_json(self, name: str, payload: dict) -> Path:
        """Into ``metrics/``, indented (:func:`_json_value`: a number that is not finite is written as null, JSON has no NaN)."""
        path = self.metrics / name
        path.write_text(json.dumps(_json_value(payload), indent=2, allow_nan=False), encoding="utf-8")
        return path

    def snapshot(self, config: dict, extra: dict | None = None) -> Path:
        """``config_snapshot.json``: the configuration, its file (relative to the repository) and what the run adds (``extra``)."""
        path = config.get("_path")
        if path is not None:
            try:
                path = Path(path).resolve().relative_to(REPO).as_posix()
            except ValueError:
                path = Path(path).name
        payload = {
            "config": {k: v for k, v in config.items() if not k.startswith("_")},
            "config_file": path,
        }
        payload.update(extra or {})
        return self.write_json("config_snapshot.json", payload)


def read_csv(path) -> list[dict]:
    """The rows of a table written by :meth:`OutputDir.write_csv`, as dicts: numbers as floats, '|'-joined lists as arrays
    (of floats, of complex numbers, or a list of words), 'True' / 'False' as bools, '' as None.

    A list does not always come back as a list: one of one element is written as that element alone and read back as a single
    value, not a list, and an empty one is written as '' and read back as None."""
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
        return repr(complex(v)).strip("()")
    return v


def _parse(v):
    """A cell of :func:`_cell` read back."""
    if v is None or v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    if "|" in v:
        parts = v.split("|")
        try:
            return (
                np.array([complex(x) for x in parts])
                if any(x.endswith("j") for x in parts)
                else np.array([float(x) for x in parts])
            )
        except ValueError:  # a list of words
            return parts
    try:
        return float(v)
    except ValueError:
        try:
            return complex(v) if v.endswith("j") else v
        except ValueError:
            return v


def _json_value(v):
    """A payload as JSON can hold it: arrays as lists, NumPy numbers as Python's, complex numbers as {"re", "im"}, a number that
    is not finite as None. A value of any other type than these, a string, None, a list, a tuple or a dict is a TypeError."""
    if isinstance(v, dict):
        return {str(k): _json_value(w) for k, w in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_value(w) for w in v]
    if isinstance(v, np.ndarray):
        return _json_value(v.tolist())
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, complex):
        return {"re": _json_value(v.real), "im": _json_value(v.imag)}
    if v is None or isinstance(v, str):
        return v
    raise TypeError(f"no JSON for a {type(v).__name__}: {v!r}")
