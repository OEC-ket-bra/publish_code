"""Fig. 2, what the group writes: the tables (metrics/) and the arrays (raw/) of its runs, from what the runner has measured --
nothing is measured here -- and where a run finds the plane run it reads (:func:`plane_table`, :func:`attractors_file`,
:func:`array_key`).

* a plane run: plane.csv, raw/attractors.npz and raw/tails.npz (:func:`write_plane`); for the mixture, spectrum.csv and
  records.csv (:func:`write_triangle`);
* a sections run: sections.csv and raw/sections.npz (:func:`write_sections`);
* the curves: curves.json (:func:`write_curves`);
* the mixture's own fixed points: fixed_points.csv, bifurcations.csv and events.json (:func:`write_fixed_points`).
"""

from __future__ import annotations

import numpy as np

from rcbif.io import OUTPUTS


def plane_table(experiment):
    """plane.csv of the plane run ``experiment`` (``<group>/<run>`` under outputs/; also in a smoke run, which reads the full
    run): what the box of a model, the sections and the curves read."""
    return OUTPUTS / experiment / "metrics" / "plane.csv"


def attractors_file(experiment):
    """raw/attractors.npz of the plane run ``experiment`` (:func:`write_plane`): what the sections start from."""
    return OUTPUTS / experiment / "raw" / "attractors.npz"


def array_key(kind, index):
    """The key of one point's array in a run's npz files, ``<kind>_<index>``, the index being the point's row in plane.csv (its
    ``index`` column) in five digits: ``end`` (the rank-1 attractor's end state) and ``sec`` (the x maxima of its tail) in
    attractors.npz, ``tail`` (that tail, in (x, y, z)) in tails.npz, ``y`` (the section sequence) in sections.npz."""
    return f"{kind}_{int(index):05d}"


def write_triangle(out, setup, tri):
    """For a plane run of the mixture (``tri``: :class:`rcbif.rossler_full_observe.train_point.Triangle`): spectrum.csv, the
    reservoir's own rows (:meth:`rcbif.configuration_reservoir.Reservoir.spectrum_rows` of the three readouts), and records.csv
    (:func:`write_records`)."""
    out.write_csv("spectrum.csv", tri.res.spectrum_rows(tri.W))
    write_records(out, setup, tri.vertices, tri.records)


def write_records(out, setup, vertices, records):
    """records.csv: the record of the target at every vertex (a, c) of the triangle (``records``, as the triangle keeps them:
    :meth:`rcbif.rossler_full_observe.setup.Setup.record`), the warm-up and the rows the readout is fitted on (the check rows
    after them are left out), the warm-up rows flagged."""
    rows = []
    for (a, c), u in zip(vertices, records):
        rows += [
            {
                "a": float(a),
                "c": float(c),
                "step": i,
                "warm": i < setup.warm,
                "x": float(v[0]),
                "y": float(v[1]),
                "z": float(v[2]),
            }
            for i, v in enumerate(u[: setup.warm + setup.rows])
        ]
    out.write_csv("records.csv", rows)


def write_plane(out, points, results, keep_tails):
    """The points of a plane run (``points``: their (a, c); ``results``: per point, in the same order, the row, end state,
    section and tail of :func:`rcbif.rossler_full_observe.pred_point.point_row`, the row with its ``index``): plane.csv, one row
    per point; raw/attractors.npz, ``ac`` (the points), end_<index> where the point has an end state and sec_<index> at every
    point; and, with ``keep_tails``, raw/tails.npz, ``ac`` and tail_<index> where the point has a tail."""
    out.write_csv("plane.csv", [row for row, _, _, _ in results])
    ends = {array_key("end", k): end for k, (_, end, _, _) in enumerate(results) if end is not None}
    secs = {array_key("sec", k): sec for k, (_, _, sec, _) in enumerate(results)}
    np.savez_compressed(out.raw / "attractors.npz", ac=np.array(points), **ends, **secs)
    if keep_tails:
        tails = {array_key("tail", k): tail for k, (_, _, _, tail) in enumerate(results) if tail is not None}
        np.savez_compressed(out.raw / "tails.npz", ac=np.array(points), **tails)


def write_sections(out, results):
    """A sections run (``results``: per point its row and its section sequence, None where there is none):
    sections.csv, one row per point (its index in the plane run, a, c, and :func:`rcbif.rossler_full_observe.return_map.section_row`
    or the kind ``diverged``), and raw/sections.npz, y_<index> for every sequence."""
    out.write_csv("sections.csv", [row for row, _ in results])
    sequences = {array_key("y", row["index"]): sequence for row, sequence in results if sequence is not None}
    np.savez_compressed(out.raw / "sections.npz", **sequences)


def write_curves(out, curves):
    """curves.json: the target's analytic curves (``fold``, ``zero_hopf``, ``hopf_P2``, ``hopf_P1``:
    :func:`rcbif.rossler_full_observe.curves.analytic_curves`) and, under the name of every plane run read, the Hopf crossings
    of its census (``hopf_P2``, ``hopf_P1``: :func:`rcbif.rossler_full_observe.curves.census_crossings`)."""
    out.write_json("curves.json", curves)


def write_fixed_points(out, rows, bifurcations, columns, zero_hopf, cfg, seconds):
    """The mixture's own fixed points (:mod:`rcbif.rossler_full_observe.continuation`): fixed_points.csv (the branch of every
    column, one row per point), bifurcations.csv (one row per fold or Hopf point, without its state) and events.json (the summary
    of every column; the Zero-Hopf point as (a, c) where Newton converged on it, else null, and its row; the run's ``c_window``
    and ``continuation``; the seconds the run took)."""
    out.write_csv("fixed_points.csv", rows)
    out.write_csv("bifurcations.csv", [{k: v for k, v in b.items() if k != "state"} for b in bifurcations])
    out.write_json(
        "events.json",
        {
            "columns": columns,
            "zero_hopf": [zero_hopf["a"], zero_hopf["c"]] if zero_hopf is not None and zero_hopf["converged"] else None,
            "zero_hopf_point": zero_hopf,
            "c_window": cfg["c_window"],
            "continuation": cfg["continuation"],
            "seconds": seconds,
        },
    )
