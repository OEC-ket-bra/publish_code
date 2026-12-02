"""Fig. 3, the tables only Fig. 3 writes: the records of the training points (records.csv), the training-point models
(train_point_models.csv) and, in a seed study, the verdicts and the route of every seed and the share of each class. The tables
of a sweep and the events of a seed study are those of :mod:`rcbif.lorenz_route.tables`. No measurement here: records.csv
integrates the target's records again (the same orbits the models were trained on), the rest is written from what the run
measured.
"""

from __future__ import annotations


def readout_summary(info):
    """The columns of a table that say what the least-squares solve kept (:func:`rcbif.run_reservoir.fit_readout`)."""
    info = info or {}
    return {f"readout_{k}": info.get(k) for k in ("rows", "rcond", "rank", "kept_min", "dropped_max", "w_out_max_abs")}


def write_records(out, setup, train_points):
    """records.csv: the record of the target at every training point -- on its attractor, the warm-up and the rows the readout
    is fitted on (the check rows after them are left out), the warm-up rows flagged -- in its three coordinates, of which the
    loop is given x alone."""
    rows = []
    for rho in train_points:
        u = setup.attractor_record(float(rho), setup.warm + setup.rows)
        rows += [
            {"rho": float(rho), "step": i, "warm": i < setup.warm, "x": float(v[0]), "y": float(v[1]), "z": float(v[2])}
            for i, v in enumerate(u)
        ]
    out.write_csv("records.csv", rows)


# the scalar entries of a training-point model's row: its verdict, what the verdict is made of, the fit and the sizes
MODEL_VALUES = (
    "rho",
    "success",
    "label",
    "loop_absx_max",
    "truth_absx_max",
    "vpt_from_start_LT",
    "vpt_mean_LT",
    "vpt_min_LT",
    "fit",
    "W_out_norm",
    "M_norm",
)
# what seeds.json keeps of each training-point model: those, the exponents, the record of the readout's solve and M
MODEL_KEYS = MODEL_VALUES + ("loop_ls", "truth_ls", "readout", "M")


def model_row(r):
    """One training-point model as a row of train_point_models.csv: the verdict and what it is made of (the label, the size and
    the exponents of its closed loop against the target's, the valid prediction times), the fit and M = W_out Q."""
    out = {k: r[k] for k in MODEL_VALUES}
    for j in range(3):
        out[f"loop_le{j + 1}"] = r["loop_ls"][j]
        out[f"truth_le{j + 1}"] = r["truth_ls"][j]
    for j, v in enumerate(r["M"][0]):  # M = W_out Q: three entries with anchoring, one with the random input layer
        out[f"M{j + 1}"] = v
    out.update(readout_summary(r["readout"]))
    return out


def route_columns(models, route):
    """What a seed study adds to a seed's row of seeds.csv: whether its two training-point models reproduce their training
    points, the flags its route is classified by, the class and the route."""
    return {
        "train_point_A_ok": models[0]["success"],
        "train_point_B_ok": models[1]["success"],
        **route["flags"],
        "route_class": route["class"],
        "route_description": route["description"],
        "route": route["route"],
    }


def class_summary(seed_rows):
    """What a seed study adds to summary.json: over the seeds ``seed_rows`` of one method, the seeds of each class, the seeds
    whose two training-point models both reproduce their training points, the share of class A over all seeds and over those."""
    classes = {}
    for r in seed_rows:
        classes.setdefault(r["route"]["class"], []).append(r["seed"])
    both = [r["seed"] for r in seed_rows if all(m["success"] for m in r["models"])]
    A = [r["seed"] for r in seed_rows if r["route"]["class"] == "A"]
    A_both = [s for s in A if s in both]
    return {
        "n_seeds": len(seed_rows),
        "classes": dict(sorted(classes.items())),
        "both_train_point_models_pass": both,
        "n_both_train_point_models_pass": len(both),
        "class_A": A,
        "rate_all": len(A) / len(seed_rows),
        "class_A_given_train_point_pass": A_both,
        "rate_given_train_point_pass": (len(A_both) / len(both)) if both else None,
    }
