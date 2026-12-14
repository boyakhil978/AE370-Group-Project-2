"""Exact modes of a cantilever with a linear rotational spring at x_c.

These are the linear limits of the breathing-crack IBVP:
  * kappa = inf  -> intact cantilever (crack permanently closed),
  * finite kappa -> crack permanently open.
In either limit the IBVP is linear, and a single mode evolves exactly as
phi_j(x) cos(omega_j t), with omega_j = beta_j^2 (non-dimensional units).
"""
import numpy as np
from scipy.optimize import brentq


def _basis(b, x):
    """Rows: [phi, phi', phi'', phi'''] for the basis cos, sin, cosh, sinh (bx)."""
    c, s, ch, sh = np.cos(b * x), np.sin(b * x), np.cosh(b * x), np.sinh(b * x)
    return np.array([[c, s, ch, sh],
                     [-b * s, b * c, b * sh, b * ch],
                     [-b**2 * c, -b**2 * s, b**2 * ch, b**2 * sh],
                     [b**3 * s, -b**3 * c, b**3 * sh, b**3 * ch]])


def _system(b, x_c, kappa):
    """8x8 matrix of BCs and interface conditions for coefficients (a1, a2)."""
    S = np.zeros((8, 8))
    B0, Bc, B1 = _basis(b, 0.0), _basis(b, x_c), _basis(b, 1.0)
    S[0, :4], S[1, :4] = B0[0], B0[1]                  # clamped root
    S[2, 4:], S[3, 4:] = B1[2], B1[3]                  # free tip
    S[4, :4], S[4, 4:] = Bc[0], -Bc[0]                 # continuous deflection
    S[5, :4], S[5, 4:] = Bc[2], -Bc[2]                 # continuous moment
    S[6, :4], S[6, 4:] = Bc[3], -Bc[3]                 # continuous shear
    if np.isinf(kappa):                                # no slope jump
        S[7, :4], S[7, 4:] = Bc[1], -Bc[1]
    else:                                              # kappa (phi2' - phi1') = phi1''
        S[7, :4] = -kappa * Bc[1] - Bc[2]
        S[7, 4:] = kappa * Bc[1]
    return S


def _det(b, x_c, kappa):
    S = _system(b, x_c, kappa)
    S /= np.abs(S).max(axis=1, keepdims=True)          # row scaling
    return np.linalg.det(S)


def frequencies(x_c, kappa, n_modes=3, b_max=20.0, n_scan=4000):
    """First n_modes natural frequencies omega_j = beta_j^2."""
    grid = np.linspace(0.3, b_max, n_scan)
    d = np.array([_det(b, x_c, kappa) for b in grid])
    roots = []
    for i in range(n_scan - 1):
        if d[i] == 0 or d[i] * d[i + 1] < 0:
            roots.append(brentq(_det, grid[i], grid[i + 1], args=(x_c, kappa), xtol=1e-14))
        if len(roots) == n_modes:
            break
    return np.array(roots) ** 2


def mode_shape(x_c, kappa, omega):
    """Mode shape for frequency omega, normalised so that phi(1) = 1.

    Returns callables (phi, dphi_left, dphi_right) of x; phi is continuous
    and the slope may jump at x_c.
    """
    b = np.sqrt(omega)
    _, _, vt = np.linalg.svd(_system(b, x_c, kappa))
    a = vt[-1]
    a1, a2 = a[:4], a[4:]
    scale = _basis(b, 1.0)[0] @ a2
    a1, a2 = a1 / scale, a2 / scale

    def phi(x):
        x = np.asarray(x, dtype=float)
        left = np.einsum('i...,i->...', _basis(b, x)[0], a1)
        right = np.einsum('i...,i->...', _basis(b, x)[0], a2)
        return np.where(x <= x_c, left, right)

    def dphi_left(x):
        return _basis(b, x)[1] @ a1

    def dphi_right(x):
        return _basis(b, x)[1] @ a2

    return phi, dphi_left, dphi_right
