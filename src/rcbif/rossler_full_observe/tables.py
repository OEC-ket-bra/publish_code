"""Fig. 2, the tables only Fig. 2 writes besides its planes: records.csv, the records the vertex models of the triangle are fitted on.
Nothing is computed here but the records themselves (:func:`rcbif.rossler_full_observe.train_point.record`).
"""

from __future__ import annotations

from rcbif.rossler_full_observe import train_point


def write_records(out, setup, vertices):
    """records.csv: the record of the target at every vertex (a, c) of the triangle, the warm-up and the rows the readout is fitted
    on (the check rows after them are left out), the warm-up rows flagged."""
    rows = []
    for a, c in vertices:
        u = train_point.record(setup, float(a), float(c))
        if u is None:
            raise ValueError(f"the record of the vertex ({a}, {c}) leaves")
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
