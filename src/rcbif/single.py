"""Training and evaluation of ONE reservoir at one rho, x observed (the single models the mixtures are made of).

attractor regime (rho above the target's end of chaos and the orbit from the attractor start, after its transient, has not
  settled): one record, warm-up + ``rows`` training rows + ``check`` rows (+ a continuation the shape is compared with). Checks:
  one-step fit; the in-sample valid prediction time (from the first training state, NRMSE > 0.5, in Lyapunov times of the
  target's lambda_1 at rho) and the out-of-sample one (50 starts in the check rows); the loop from the end of training with the
  windows: the reading (diverged / saturated / fixed point / the classifier on the x maxima) with the loop's Lyapunov spectrum;
  the return map of the |x| maxima against the target's; sign changes and the range of |x|; the linear decoding of the hidden
  (x, y, z); M = W_out Q; the moving eigenvalues; the loop's fixed points (Newton from the equilibrium seeds) and their
  multipliers.
transient regime (otherwise): the transient starts (the mirror pair), warm-up + ``rows`` rows each, nothing discarded
  (training); the test starts (test). Checks: one-step fit; prediction of each test transient (warm-up by teacher forcing, then the loop):
  valid time and the equilibrium the loop ends on against the target's; the loop's fixed points at C+- and their multipliers
  against e^{dt J(C+-)}; the reading of long loops from the training starts; the decoding; M; the moving eigenvalues.
Whether the model reproduces its point: :func:`attractor_success` / :func:`transient_success` (the other checks are recorded).
"""

from __future__ import annotations

import numpy as np

from rcbif import lorenz_x as L
from rcbif.mixing import Loop
from rcbif.readout import drive_states, fit

_TRUTH_LS = {}


def truth_ls_cached(setup: L.Setup, rho, u0, total_tu=1000.0):
    key = (round(float(rho), 6), float(total_tu))
    if key not in _TRUTH_LS:
        _TRUTH_LS[key] = setup.true_lyapunov(rho, u0, total_tu=total_tu)
    return _TRUTH_LS[key]


def decode(states_train, hidden_train, states_test, hidden_test):
    """Linear decoding of the hidden state (x, y, z) from the reservoir state: NRMSE per coordinate on the test rows."""
    W, *_ = np.linalg.lstsq(states_train, hidden_train, rcond=None)
    pred = states_test @ W
    return [
        float(np.sqrt(np.mean((pred[:, i] - hidden_test[:, i]) ** 2) / np.var(hidden_test[:, i])))
        for i in range(hidden_test.shape[1])
    ]


def fixed_point_census(setup: L.Setup, loop, rho, extra_seeds=()):
    """Fixed points of the loop from the equilibrium seeds and extra states, named by their x."""
    seeds = loop.equilibrium_seeds(setup.equilibrium_xs(rho)) + [np.asarray(s, float) for s in extra_seeds]
    out = []
    for f in loop.fixed_points(seeds):
        out.append(
            {
                "x": f["x"],
                "equilibrium": setup.which_equilibrium(f["x"], rho),
                "multipliers": [[float(m.real), float(m.imag)] for m in f["multipliers"]],
                "stable": f["stable"],
                "saturation": f["saturation"],
            }
        )
    return out


def multiplier_match(setup: L.Setup, fps, rho):
    """For the loop's fixed point at C+ (or C-): its complex pair and real multiplier against e^{dt J(C+)} (the same for C-)."""
    if rho <= 1.0:
        return {}
    tm = setup.eq_multipliers(rho, "C+")
    tp = tm[np.abs(tm.imag) > 1e-12]
    tr = tm[np.abs(tm.imag) <= 1e-12]
    out = {
        "truth_pair": [float(abs(tp[0])), float(abs(np.angle(tp[0])))] if tp.size else None,
        "truth_real": float(tr.real[0]) if tr.size else None,
    }
    for f in fps:
        if f["equilibrium"] not in ("C+", "C-"):
            continue
        mu = np.array([complex(a, b) for a, b in f["multipliers"]])[:3]
        mp = mu[np.abs(mu.imag) > 1e-9]
        mr = mu[np.abs(mu.imag) <= 1e-9]
        key = f["equilibrium"]
        out[key] = {
            "pair": [float(abs(mp[0])), float(abs(np.angle(mp[0])))] if mp.size else None,
            "real": float(mr.real[np.argmax(np.abs(mr))]) if mr.size else None,
            "stable": f["stable"],
        }
        if mp.size and tp.size:
            out[key]["pair_err_mod"] = float(abs(abs(mp[0]) - abs(tp[0])))
            out[key]["pair_err_arg"] = float(abs(abs(np.angle(mp[0])) - abs(np.angle(tp[0]))) / abs(np.angle(tp[0])))
    return out


def eval_attractor(setup: L.Setup, res, rho):
    rec, windows = setup.records, setup.windows
    warm, rows, check, tail_len = rec["warm_attractor"], rec["rows"], rec["check"], rec["long_tail"]
    traj = setup.attractor_record(rho, warm + rows + check + tail_len)
    x = traj[:, 0]
    states = drive_states(res, x[: warm + rows + check])
    w_out, fit_err, S, T, info = fit(
        [(states[warm : warm + rows], x[warm : warm + rows, None])], setup.ridge, setup.rcond
    )
    tls = truth_ls_cached(setup, rho, traj[warm + rows + check - 1], rec["truth_tu"])
    lam = tls[0]
    lt = 1.0 / (max(lam, 1e-3) * setup.dt)
    th = setup.thresholds(lam)
    reach = float(np.ptp(T))
    centre = float(np.mean(T))
    loop = Loop(
        res, [w_out], dt=setup.dt, th=th, reach=reach, centre=centre, le_steps=windows.le_steps, listen_steps=warm
    )
    vin = L.vpt_in_sample(loop, states[warm], x[warm : warm + rows + check], lam, setup.dt)
    starts = warm + rows + np.linspace(0, check - 1, 50, dtype=int)
    vm, vmin, _ = L.vpt_starts(loop, states, x, starts, 20 * int(lt) + 10, lt)
    # the windows for the label and the exponents (rollout 6000, the last 4500 read; Lyapunov 4000 steps) ...
    outs, Sf, esc = loop.rollout_escaping(
        states[warm + rows][None, :], windows.rollout_steps, keep_from=windows.rollout_transient
    )
    row = {
        "regime": "attractor",
        "rho": float(rho),
        "fit": fit_err,
        "readout": info,
        "vpt_in_sample_LT": vin["vpt_lyapunov_times"],
        "vpt_in_sample_capped": vin["capped"],
        "vpt_mean_LT": vm,
        "vpt_min_LT": vmin,
        "lt_lambda": lam,
        "truth_ls": tls,
        "reach": reach,
        "escaped": bool(esc[0]),
    }
    tail_truth = x[warm + rows + check : warm + rows + check + tail_len]
    zt = L.xmax_series(tail_truth)
    row["truth_sign_changes"] = int(np.sum(np.diff(np.sign(tail_truth)) != 0))
    row["truth_absx_range"] = [float(np.abs(tail_truth).min()), float(np.abs(tail_truth).max())]
    row["truth_xmax"] = zt.tolist()
    ls = loop.lyapunov(states[warm + rows], windows.le_steps) if not esc[0] else [float("nan")] * 3
    lab = L.label_tail(loop, outs[:, 0], Sf[0], setup.channel, exponents=ls)
    row["label"] = lab["label"]
    row["loop_ls"] = ls
    # ... and a long rollout (continuing the first) for the shape, over the same length as the target's tail
    if lab["label"] not in ("diverged", "saturated"):
        outs2, Sf2, esc2 = loop.rollout_escaping(Sf[0][None, :], tail_len)
        tail = outs2[:, 0]
        if esc2[0]:
            lab = {"label": "diverged"}
            row["label"] = "diverged (long rollout)"
    if lab["label"] not in ("diverged", "saturated"):
        zl = L.xmax_series(tail)
        d, cov = L.tent_distance(zl, zt)
        row.update(
            loop_sign_changes=int(np.sum(np.diff(np.sign(tail)) != 0)),
            loop_absx_range=[float(np.abs(tail).min()), float(np.abs(tail).max())],
            tent_distance=d,
            tent_coverage=cov,
            loop_xmax=zl.tolist(),
            period=int(lab.get("period", 0)),
            decay=float(lab.get("decay", 1.0)),
        )
        if lab["label"] == "fixed point":
            row["fixed_point_at"] = setup.which_equilibrium(tail[-1], rho)
    else:
        row.update(
            loop_sign_changes=None, loop_absx_range=None, tent_distance=float("nan"), tent_coverage=0.0, loop_xmax=[]
        )
    tr = slice(warm, warm + rows)
    te = slice(warm + rows, warm + rows + check)
    row["decode_xyz"] = decode(
        states[tr], traj[warm - 1 : warm + rows - 1], states[te], traj[warm + rows - 1 : warm + rows + check - 1]
    )
    Mq = res.M(w_out)
    row["M"] = Mq.tolist()
    row["M_norm"] = float(np.linalg.norm(Mq))
    row["W_out_norm"] = float(np.linalg.norm(w_out))
    row["moving_eigs"] = [[float(v.real), float(v.imag)] for v in res.moving_eigs(w_out)]
    fps = fixed_point_census(setup, loop, rho, extra_seeds=[S[0], S[-1]] + ([Sf[0]] if not esc[0] else []))
    row["fixed_points"] = fps
    row["multiplier_match"] = multiplier_match(setup, fps, rho)
    row["max_abs_train_state"] = float(np.abs(S).max())
    row["success"] = attractor_success(row)
    return row, w_out, S


def attractor_success(r):
    """A single model trained on the attractor reproduces it when its closed loop is chaotic (the classifier), its |x| stays below
    1.25 times the target's largest |x|, its three Lyapunov exponents match the target's (lambda_1 within 0.5-1.6 times the
    target's, |lambda_2| < 0.2, lambda_3 within 0.4-1.6 times the target's) and it predicts the training interval for at least
    2 Lyapunov times. (The number of sign changes of x and the return map of the maxima are recorded, not tested.)"""
    if r["label"] != "chaotic" or r["loop_absx_range"] is None:
        return False
    z_ok = r["loop_absx_range"][1] < 1.25 * r["truth_absx_range"][1]
    ls = r["loop_ls"]
    t = r["truth_ls"]
    ls_ok = (
        np.all(np.isfinite(ls))
        and 0.5 * t[0] <= ls[0] <= 1.6 * t[0]
        and abs(ls[1]) < 0.2
        and 0.4 * t[2] >= ls[2] >= 1.6 * t[2]
    )
    return bool(z_ok and ls_ok and r["vpt_in_sample_LT"] >= 2.0)


def eval_transients(setup: L.Setup, res, rho):
    """The classifier's gates are those of ``lambda1_gate`` (the target here has no positive exponent)."""
    rec, windows = setup.records, setup.windows
    warm, rows, rows_test = rec["warm_transient"], rec["rows"], rec["rows_test"]
    ics_train = np.array(setup.transient_starts, float)
    ics_test = L.box_ics(int(setup.test_starts["n"]), seed=int(setup.test_starts["seed"]))
    pairs, hid_tr, st_tr, starts = [], [], [], []
    for ic in ics_train:
        traj = setup.trajectory(rho, ic, warm + rows)
        x = traj[:, 0]
        st = drive_states(res, x)
        pairs.append((st[warm : warm + rows], x[warm : warm + rows, None]))
        st_tr.append(st[warm : warm + rows])
        hid_tr.append(traj[warm - 1 : warm + rows - 1])
        starts.append(st[warm])
    w_out, fit_err, S, T, info = fit(pairs, setup.ridge, setup.rcond)
    reach = float(np.ptp(T))
    centre = float(np.mean(T))
    loop = Loop(
        res,
        [w_out],
        dt=setup.dt,
        th=setup.thresholds(),
        reach=reach,
        centre=centre,
        le_steps=windows.le_steps,
        listen_steps=rec["warm_attractor"],
    )
    var = float(np.var(T))
    var = var if var > 1e-12 else 1.0
    tests, st_te, hid_te = [], [], []
    for ic in ics_test:
        traj = setup.trajectory(rho, ic, warm + rows_test)
        x = traj[:, 0]
        st = drive_states(res, x[:warm])  # teacher forcing for the warm-up only
        st_full = drive_states(res, x)
        st_te.append(st_full[warm : warm + rows_test])
        hid_te.append(traj[warm - 1 : warm + rows_test - 1])
        outs, Sf, esc = loop.rollout_escaping(st[warm][None, :], rows_test)
        o = outs[:, 0]
        e = np.sqrt((x[warm : warm + rows_test] - o) ** 2 / var)
        bad = np.flatnonzero(~(e <= 0.5))
        t_valid = float((bad[0] if bad.size else rows_test) * setup.dt)
        truth_end = (
            setup.which_equilibrium(x[-1], rho)
            if np.ptp(x[-500:]) < 1e-2 * max(1.0, abs(x[-1])) + 1e-6
            else "not settled"
        )
        loop_end = (
            "escaped"
            if esc[0]
            else (
                setup.which_equilibrium(o[-1], rho)
                if np.ptp(o[-500:]) < 1e-2 * max(1.0, abs(o[-1])) + 1e-6
                else "not settled"
            )
        )
        tests.append(
            {"ic": [float(v) for v in ic], "t_valid_tu": t_valid, "truth_end": truth_end, "loop_end": loop_end}
        )
    settled = [t for t in tests if t["truth_end"] != "not settled"]
    row = {
        "regime": "transient",
        "rho": float(rho),
        "fit": fit_err,
        "readout": info,
        "tests": tests,
        "n_tests": len(tests),
        "n_settled": len(settled),
        "reach": reach,
        "end_agree": sum(1 for t in settled if t["loop_end"] == t["truth_end"]),
        "t_valid_median_tu": float(np.median([t["t_valid_tu"] for t in tests])),
    }
    outs, Sf, esc = loop.rollout_escaping(np.array(starts), windows.rollout_steps, keep_from=windows.rollout_transient)
    labs = []
    for k in range(len(starts)):
        lab = L.label_tail(loop, outs[:, k], Sf[k], setup.channel)["label"]
        labs.append(setup.which_equilibrium(outs[-1, k], rho) if lab == "fixed point" else lab)
    row["loop_labels_from_training_starts"] = labs
    fps = fixed_point_census(setup, loop, rho, extra_seeds=[s for s, e in zip(Sf, esc) if not e][:2] + [S[0]])
    row["fixed_points"] = fps
    row["multiplier_match"] = multiplier_match(setup, fps, rho)
    tm = setup.eq_multipliers(rho, "C+") if rho > 1 else setup.eq_multipliers(rho, "origin")
    row["truth_ls"] = sorted([float(v) for v in np.log(np.abs(tm)) / setup.dt], reverse=True)
    cfp = [f for f in fps if f["equilibrium"] in ("C+", "C-")]
    row["loop_ls"] = (
        sorted([float(np.log(np.hypot(a, b)) / setup.dt) for a, b in cfp[0]["multipliers"][:3]], reverse=True)
        if cfp
        else [float("nan")] * 3
    )
    row["decode_xyz"] = decode(np.vstack(st_tr), np.vstack(hid_tr), np.vstack(st_te), np.vstack(hid_te))
    Mq = res.M(w_out)
    row["M"] = Mq.tolist()
    row["M_norm"] = float(np.linalg.norm(Mq))
    row["W_out_norm"] = float(np.linalg.norm(w_out))
    row["moving_eigs"] = [[float(v.real), float(v.imag)] for v in res.moving_eigs(w_out)]
    row["max_abs_train_state"] = float(np.abs(S).max())
    row["success"] = transient_success(row)
    return row, w_out, S


def transient_success(r):
    mm = r["multiplier_match"]
    pair_ok = any(
        k in mm and mm[k].get("pair_err_mod", 1) < 2e-3 and mm[k].get("pair_err_arg", 1) < 0.05 and mm[k].get("stable")
        for k in ("C+", "C-")
    )
    ends_ok = r["n_settled"] == 0 or r["end_agree"] >= 0.75 * r["n_settled"]
    no_escape = not any(lab in ("diverged", "saturated") for lab in r["loop_labels_from_training_starts"])
    return bool(pair_ok and ends_ok and no_escape)


def train_at(setup: L.Setup, res, rho):
    """One single model at rho by the regime's recipe; returns (row, W_out, training states)."""
    if setup.attractor_regime(rho):
        return eval_attractor(setup, res, rho)
    row, w_out, S = eval_transients(setup, res, rho)
    if rho >= setup.end_of_chaos:
        row["regime"] = "transient (settled attractor record)"
    return row, w_out, S
