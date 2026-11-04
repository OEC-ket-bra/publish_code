"""What every figure script shares: the colours of the orbit labels, the styles of the three exponents, the legend box, and the
readers of the committed tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUTPUTS = REPO / "outputs"
FIGURES = REPO / "figures"

LABEL_COLOURS = {"chaotic": "#c0392b", "fixed point": "#1f4e9c", "diverged": "0.6", "saturated": "0.4", "unresolved": "#8e44ad", "torus": "#16a085"}
LE_STYLE = (("#d81b60", "o", "-"), ("#2e7d32", "s", "--"), ("#6d4c41", "^", ":"))   # lambda_1, lambda_2, lambda_3: colour, RC marker, truth line style
LEG = dict(frameon=True, framealpha=0.5, edgecolor="none", fancybox=False, handletextpad=0.4, columnspacing=1.0, borderpad=0.3)


def colour(label):
    return LABEL_COLOURS.get(label, "#e67e22" if str(label).startswith("period") else "k")


def read_csv(path):
    """The rows of a metrics table as dicts: numbers as floats, '|'-joined lists as arrays, 'True'/'False' as bools, '' as None."""
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({k: _parse(v) for k, v in r.items()})
    return rows


def _parse(v):
    if v is None or v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    if "|" in v:
        parts = v.split("|")
        return np.array([complex(x) for x in parts]) if any(x.endswith("j") for x in parts) else np.array([float(x) for x in parts])
    try:
        return float(v)
    except ValueError:
        try:
            return complex(v) if v.endswith("j") else v
        except ValueError:
            return v


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def figure_dir(experiment):
    d = FIGURES / experiment; d.mkdir(parents=True, exist_ok=True); return d
