"""Fast checks of the method (run with:  python -m pytest -q)."""
import numpy as np
import pytest

from crackbeam import (CrackParams, BilinearSolver, build_mesh, tip_load, nodal_values,
                       static_deflection, simulate, analytic)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_bilinear_solver_satisfies_equation(sign):
    rng = np.random.default_rng(0)
    B = rng.standard_normal((6, 6))
    A = B @ B.T + 6 * np.eye(6)
    g = rng.standard_normal(6)
    b = sign * rng.standard_normal(6)
    ko, kc = 2.0, 50.0
    q, delta, s = BilinearSolver(A, g, ko, kc).solve(b)
    assert np.isclose(delta, g @ q)
    assert np.isclose(s, (ko if delta > 0 else kc) * delta)
    assert np.allclose(A @ q + s * g, b)


@pytest.mark.parametrize("x_c", [0.25, 0.6])
def test_static_tip_load_matches_beam_theory(x_c):
    # Open crack: w(1) = P/3 + P (1 - x_c)^2 / kappa; closed crack: w(1) = P/3.
    kappa = 5.0
    mesh = build_mesh(10, x_c)
    p = CrackParams(x_c, kappa)
    up = static_deflection(mesh, p, tip_load(mesh, 1.0))[mesh.tip]
    down = static_deflection(mesh, p, tip_load(mesh, -1.0))[mesh.tip]
    assert np.isclose(up, 1 / 3 + (1 - x_c) ** 2 / kappa)
    assert np.isclose(down, -1 / 3)


def test_intact_frequencies():
    beta = np.array([1.875104, 4.694091, 7.854757])
    assert np.allclose(analytic.frequencies(0.3, np.inf, 3), beta**2, rtol=1e-6)


def test_open_crack_mode_evolves_exactly():
    x_c, kappa = 0.3, 5.0
    om = analytic.frequencies(x_c, kappa, 1)[0]
    phi, dl, dr = analytic.mode_shape(x_c, kappa, om)
    mesh = build_mesh(20, x_c)
    q0 = nodal_values(mesh, phi, dl, dr)
    s = simulate(mesh, CrackParams(x_c, kappa, kappa), q0, 0 * q0, 2e-3, 3.0)
    assert np.max(np.abs(s.tip - np.cos(om * s.t))) < 1e-3


def test_breathing_is_stable_and_switches():
    mesh = build_mesh(10, 0.3)
    p = CrackParams(0.3, 2.0)
    q0 = static_deflection(mesh, p, tip_load(mesh, 1.0))
    s = simulate(mesh, p, q0, 0 * q0, 1e-3, 5.0)
    assert np.all(s.energy <= s.energy[0] * (1 + 1e-9))     # BDF2 never adds energy here
    assert np.any(s.dtheta > 0) and np.any(s.dtheta == 0)   # both open and closed phases


@pytest.mark.parametrize("scheme", ["bdf2", "trap"])
def test_second_order_in_time(scheme):
    # Linear limit from an exact mode: halving dt must cut the error by about 4.
    x_c, kappa = 0.3, 5.0
    om = analytic.frequencies(x_c, kappa, 1)[0]
    phi, dl, dr = analytic.mode_shape(x_c, kappa, om)
    mesh = build_mesh(16, x_c)
    q0 = nodal_values(mesh, phi, dl, dr)
    p = CrackParams(x_c, kappa, kappa)
    errs = []
    for dt in (4e-3, 2e-3):
        s = simulate(mesh, p, q0, 0 * q0, dt, 4.0, scheme=scheme)
        errs.append(np.max(np.abs(s.tip - np.cos(om * s.t))))
    order = np.log2(errs[0] / errs[1])
    assert 1.8 < order < 2.2
