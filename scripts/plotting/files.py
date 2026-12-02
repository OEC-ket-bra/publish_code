"""Where the committed tables and the figures are, how the tables are read, and the runs and grid points a script's command line
names, checked against them (a mistyped name stops the script rather than leaving a panel out)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rcbif.io import read_csv  # noqa: F401  (the tables' reader; the figure scripts take it from here)

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"
FIGURES = REPO / "figures"
PAD = 0.03  # inches of white around the tight box of a saved figure
NONE = "none"  # a run named so on the command line is left out of the figure
ON_GRID = 1e-6  # a value given on the command line names a grid point when it lies this close to it


def read_json(path):
    """A JSON table (events.json, config_snapshot.json, ...)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table_path(name, table):
    """The path of the table ``table`` of the run outputs/<name>/metrics/. A run that does not have it is an error: a mistyped
    name would otherwise leave its panels out without a word (a run is left out by naming it 'none', :data:`NONE`)."""
    path = OUTPUTS / name / "metrics" / table
    if not path.exists():
        raise SystemExit(f"outputs/{name}/metrics/{table} is not there: no such run ('{NONE}' leaves a run out)")
    return path


def on_grid(grid, x, option):
    """The grid point at ``x``, a value given on the command line with ``option``: it must be one (no value is moved to the
    nearest grid point without a word)."""
    g = float(grid[int(np.argmin(np.abs(grid - x)))])
    if abs(g - x) > ON_GRID:
        raise SystemExit(f"{option}: {x:g} is not a grid point of the run (the nearest is {g:g})")
    return g


# an RC's input layer, as its snapshot names it: the analytic one, or the baseline's random one (which moves every eigenvalue of
# the closed loop)
INPUT_LAYERS = {"anchoring": False, "random": True}


def random_input_layer(snap):
    """Whether a run is the baseline with a random input layer, from its snapshot (config_snapshot.json): its reservoir's input
    layer (:data:`INPUT_LAYERS`). A run without a reservoir -- a target, or the gain's reference -- has no input layer, so not a
    random one."""
    if "reservoir" not in snap:  # no RC: a target, or the gain's reference
        return False
    layer = snap["reservoir"]["input_layer"]
    if layer not in INPUT_LAYERS:
        raise ValueError(f"unknown input layer {layer!r}")
    return INPUT_LAYERS[layer]


# a saved figure's resolution, by its file type: a raster at the dpi asked for, a vector without one
RESOLUTION = {"png": True, "pdf": False}


def save_figure(fig, default, out_file=None, exts=("png", "pdf"), dpi=300, extra_artists=()):
    """Write ``fig`` as ``<path>.<ext>`` for every extension: the path is ``out_file`` when given (a paper figure,
    scripts/make_paper_figures.py), else ``default`` (figures/<group>/<name>, without the extension); a raster at ``dpi``, the box
    tight (PAD) around everything drawn: the axes, their legends and texts (outside the axes too), the figure's own legends and texts
    (its title), and ``extra_artists``, what the tight box would leave out besides, a 3D axis's name. Returns the paths."""
    stem = Path(out_file) if out_file else Path(default)
    stem.parent.mkdir(parents=True, exist_ok=True)
    title = getattr(fig, "_suptitle", None)
    # the artists given replace matplotlib's own list: the legends and texts are named, or the box cuts them off (a text above
    # the axes, a legend under them)
    legends = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    texts = [t for ax in fig.axes for t in ax.texts]
    artists = [*extra_artists, *legends, *texts, *fig.legends, *fig.texts] + ([title] if title is not None else [])
    paths = []
    for ext in exts:
        if ext not in RESOLUTION:
            raise ValueError(f"unknown file type {ext!r}")
        path = stem.parent / f"{stem.name}.{ext}"
        fig.savefig(
            path,
            dpi=dpi if RESOLUTION[ext] else None,
            bbox_inches="tight",
            pad_inches=PAD,
            bbox_extra_artists=artists,
        )
        paths.append(path)
    return paths


def figure_dir(experiment):
    """The directory of a group's figures, figures/<experiment>/ (made when it is not there)."""
    d = FIGURES / experiment
    d.mkdir(parents=True, exist_ok=True)
    return d
