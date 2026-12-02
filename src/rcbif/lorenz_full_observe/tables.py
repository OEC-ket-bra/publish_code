"""Fig. 1, what only this group writes: records.csv, the records the models of the training points were fitted on (integrated
again here, the same orbits; no measurement), and the names of the branches in raw/branches.npz. The tables of a sweep and
of a seed study are those of :mod:`rcbif.lorenz_route.tables`.
"""

from __future__ import annotations

from rcbif.lorenz_full_observe import train_point

# the name of a branch of the origin's unstable manifold (:mod:`rcbif.lorenz_route.separatrix`) in raw/branches.npz
BRANCH_NAMES = {"+": "plus", "-": "minus"}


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
            for k, u in enumerate(train_point.records(setup, setup.system(float(rho))))
            for i in range(u.shape[0])
        ],
    )
