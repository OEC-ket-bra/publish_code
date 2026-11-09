"""Fast checks of the pieces the experiments are built from (seconds, no sweep)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcbif import lorenz_x as L  # noqa: E402
from rcbif.line import sweep_pair  # noqa: E402
from rcbif.mixing import Loop  # noqa: E402
from rcbif.preshape import build_preshaped  # noqa: E402
from rcbif.readout import drive_states, fit  # noqa: E402
from rcbif.reservoir import build_symmetric  # noqa: E402
from rcbif.systems import integrate, integrate_adaptive  # noqa: E402


def test_fixed_step_map_matches_adaptive_integrator():
    sys_ = L.lorenz(28.0)
    ic = (1.0, 1.0, 1.0)
    a = integrate(sys_, ic, 200, L.DT, substeps=L.SUBSTEPS)
    b = integrate_adaptive(sys_, ic, 200, L.DT, rtol=1e-13, atol=1e-13)
    assert np.max(np.abs(a - b)) < 1e-8


def test_fixed_step_map_is_bit_for_bit_scipys_solver():
    from rcbif import systems as S

    rng = np.random.default_rng(0)
    for sys_, dt, scale in ((S.Lorenz(10.0, 28.0, 8.0 / 3.0), 0.02, 15.0), (S.Rossler(0.2, 0.2, 5.7), 0.05, 5.0)):
        for n in (1, 7, 64):
            y = (rng.standard_normal((n, 3)) * scale).ravel()
            f = lambda v: sys_.rhs(v.reshape(n, 3)).ravel()  # noqa: E731
            assert np.array_equal(S._fixed_steps(f, y, dt / 2, 2), S._scipy_fixed_steps(f, y, dt / 2, 2))
        u = np.array([1.0, 1.0, 1.0])
        v = u.copy()
        f = lambda w: sys_.rhs(w.reshape(1, 3)).ravel()  # noqa: E731
        for _ in range(2000):
            u = S._fixed_steps(f, u, dt / 2, 2)
            v = S._scipy_fixed_steps(f, v, dt / 2, 2)
        assert np.array_equal(u, v)


def test_preshaped_reservoir_is_deterministic_and_invariant():
    r1 = build_preshaped(3)
    r2 = build_preshaped(3)
    assert np.array_equal(r1.a, r2.a) and np.array_equal(r1.w_in, r2.w_in)
    assert r1.invariant_residual < 1e-10 and r1.w_in_residual < 1e-10  # A Q = Q R exactly, W_in in the span of Q
    ev = np.sort_complex(np.linalg.eigvals(r1.r))
    th = np.pi / 32
    assert np.allclose(
        sorted(ev[np.abs(ev.imag) > 1e-9].imag), [-np.sin(th), np.sin(th)], atol=1e-10
    )  # the rotated pair e^{+-i theta}
    assert abs(r1.gain - 1.0) < 1e-12


def test_single_loop_is_the_closed_loop_and_mixture_weights_are_affine():
    res = build_preshaped(0)
    x = L.attractor_record(28.0, 300)[:, 0]
    st = drive_states(res, x)
    w_a, *_ = fit([(st[100:300], x[100:300, None])])
    w_b = 0.5 * w_a
    s0 = st[150]
    th = L.thresholds(0.9)
    single = Loop(res, [w_a], dt=L.DT, th=th)
    mixed = Loop(res, [w_a, w_b], [1.0, 0.0], dt=L.DT, th=th)
    half = Loop(res, [w_a, w_b], [0.5, 0.5], dt=L.DT, th=th)
    assert np.allclose(single.apply(s0), np.tanh((res.a + res.w_in @ w_a) @ s0 + res.b))
    assert np.allclose(mixed.apply(s0), single.apply(s0))
    expect = 0.5 * np.tanh((res.a + res.w_in @ w_a) @ s0 + res.b) + 0.5 * np.tanh((res.a + res.w_in @ w_b) @ s0 + res.b)
    assert np.allclose(half.apply(s0), expect)
    new, JF = half.tangent(s0, np.eye(res.n))
    d = 1e-6
    e = np.zeros(res.n)
    e[0] = d
    assert np.allclose(JF[:, 0], (half.apply(s0 + e) - half.apply(s0 - e)) / (2 * d), atol=1e-6)


def test_xmax_series_and_equilibria():
    t = np.arange(0, 20, 0.01)
    z = L.xmax_series(3.0 * np.sin(t))
    assert z.size == 6 and np.allclose(z, 3.0, atol=1e-3)
    cp, cm = L.c_pm(28.0)
    assert np.allclose(cp, [np.sqrt(72), np.sqrt(72), 27.0]) and cm[0] == -cp[0]
    assert L.which_equilibrium(cp[0], 28.0) == "C+" and L.which_equilibrium(0.1, 28.0) == "origin"


def test_sweep_walks_away_from_the_samples_and_stops_when_every_start_diverged():
    grid = np.arange(1.0, 11.0, 1.0)
    rA, rB = 5.0, 7.0
    seen = []

    def point(rho):
        seen.append(rho)
        gone = rho <= 2.0 or rho >= 9.0
        return {
            "rho": rho,
            "label": "diverged" if gone else "chaotic",
            "n_attractors": 0 if gone else 1,
            "n_diverged": 8 if gone else 0,
            "n_saturated": 0,
        }

    rows = sweep_pair(grid, rA, rB, point, batch=1)
    assert [r["rho"] for r in rows] == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]  # 1 and 10 were never computed
    assert seen[:4] == [5.0, 4.0, 3.0, 2.0]  # down from rho_A first
    rows_b = sweep_pair(grid, rA, rB, point, batch=3)  # batches give the same rows
    assert [r["rho"] for r in rows_b] == [r["rho"] for r in rows]


def test_full_observation_input_layer_moves_three_eigenvalues():
    res = build_symmetric(1, gain=0.1, n=300, sr=0.1, selection="low")
    assert res.invariant_residual < 1e-12 and res.w_in_residual < 1e-12  # A Q = Q R, W_in = gain Q
    assert np.allclose(
        res.r, np.diag(np.sort(np.linalg.eigvalsh(res.a))[:3]), atol=1e-12
    )  # the three most negative eigenvalues
    w_out = np.random.default_rng(0).standard_normal((3, 300))
    mu = np.linalg.eigvals(res.a + res.w_in @ w_out)
    moving = res.moving_eigs(w_out)
    lam = np.linalg.eigvalsh(res.a)[3:]  # the eigenvalues training cannot move
    unmatched = [v for v in mu if np.min(np.abs(lam - v)) > 1e-9]
    assert len(unmatched) == 3 and all(np.min(np.abs(moving - v)) < 1e-9 for v in unmatched)


def test_period_of_a_period_two_orbit():
    from rcbif.classify import Thresholds, period_of_section, section
    from rcbif.systems import Rossler

    u = integrate(Rossler(0.2, 0.2, 3.5), (1.0, 1.0, 0.0), 16000, 0.05)[10000:]  # (a, c) = (0.2, 3.5): period 2
    _, pts = section(u, 0)
    assert period_of_section(pts, float(np.max(np.ptp(u, axis=0))), Thresholds.for_lambda1(0.071589)) == 2


def test_measure_point_reads_the_target():
    from rcbif import lorenz_full as LF
    from rcbif.windows import Windows

    w = Windows(
        rollout_steps=1500, rollout_transient=500, le_steps=1000, max_extensions=2
    )  # short windows: a smoke test
    below = LF.measure_truth(10.0, windows=w)["point"]
    assert below["rank1_label"] == "fixed point" and below["rank1_fixed_point_class"] == "mirror pair"
    above = LF.measure_truth(28.0, windows=w)["point"]
    assert above["rank1_label"] == "chaotic" and 0.6 < above["rank1_lambda1"] < 1.2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
