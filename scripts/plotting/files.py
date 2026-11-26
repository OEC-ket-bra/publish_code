"""Where the committed tables and the figures are, and how the tables are read."""

from __future__ import annotations

import json
from pathlib import Path

from rcbif.io import read_csv  # noqa: F401  (the tables' reader; the figure scripts take it from here)

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"
FIGURES = REPO / "figures"


def read_json(path):
    """A JSON table (events.json, config_snapshot.json, ...)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def figure_dir(experiment):
    """The directory of a group's figures, figures/<experiment>/ (made when it is not there)."""
    d = FIGURES / experiment
    d.mkdir(parents=True, exist_ok=True)
    return d
