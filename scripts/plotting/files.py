"""Where the committed tables and the figures are, and how the tables are read."""

from __future__ import annotations

import json
from pathlib import Path

from rcbif.io import read_csv  # noqa: F401  (the tables' reader; the figure scripts take it from here)

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"
FIGURES = REPO / "figures"
PAD = 0.03  # inches of white around the tight box of a saved figure


def read_json(path):
    """A JSON table (events.json, config_snapshot.json, ...)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
        path = stem.parent / f"{stem.name}.{ext}"
        fig.savefig(
            path, dpi=dpi if ext != "pdf" else None, bbox_inches="tight", pad_inches=PAD, bbox_extra_artists=artists
        )
        paths.append(path)
    return paths


def figure_dir(experiment):
    """The directory of a group's figures, figures/<experiment>/ (made when it is not there)."""
    d = FIGURES / experiment
    d.mkdir(parents=True, exist_ok=True)
    return d
