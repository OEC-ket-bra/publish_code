"""Fig. 1, the table of the training records: records.csv lists the records the models of the training points were fitted on.
The tables of a sweep and of a seed study are those of :mod:`rcbif.lorenz_route.tables`.
"""

from __future__ import annotations

from rcbif.lorenz_full_observe import train_point


def write_records(out, setup, train_points):
    """records.csv: the records the models of the training points were fitted on, the warm-up rows flagged."""
    out.write_csv(
        "records.csv",
        [
            {
                "rho": float(rho),
                "start": k,
                "step": i,
                "warm": i < setup.warm,
                "x": float(u[i, 0]),
                "y": float(u[i, 1]),
                "z": float(u[i, 2]),
            }
            for rho in train_points
            for k, u in enumerate(train_point.records(setup, float(rho)))
            for i in range(u.shape[0])
        ],
    )
