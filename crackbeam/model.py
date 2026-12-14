"""Spatial discretization of a cantilever with a breathing crack.

Non-dimensional Euler-Bernoulli beam (L = EI = rho*A = 1):

    w_tt + c w_t + w_xxxx = f(x, t),   0 < x < 1, x != x_c

The crack at x_c is a rotational spring linking the slopes on its two faces:

    w_xx(x_c, t) = m(t),   m = s(dtheta),   dtheta = w_x(x_c+) - w_x(x_c-)

and s is bilinear: s = kappa_open * dtheta when the crack is open (dtheta > 0)
and s = kappa_closed * dtheta when it is closed (dtheta <= 0).
kappa_closed = inf recovers the intact beam while the crack is closed.

Space is discretized by Galerkin's method with Hermite-cubic shape functions.
Each node carries a deflection w_i and a slope theta_i. The crack node carries
two slopes (theta_c^- and theta_c^+), so the slope can jump there.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CrackParams:
    """Physical (non-dimensional) parameters of the IBVP."""
    x_c: float = 0.3            # crack location, 0 < x_c < 1
    kappa_open: float = 5.0     # open-crack rotational stiffness  k L / EI
    kappa_closed: float = np.inf  # closed-crack stiffness (inf = fully closed)
    damping: float = 0.0        # viscous damping coefficient c


@dataclass
class BeamMesh:
    """Assembled finite-element operators (clamped DOFs already removed)."""
    nodes: np.ndarray   # node coordinates, shape (N+1,)
    M: np.ndarray       # consistent mass matrix
    K: np.ndarray       # bending stiffness of the two segments (no crack spring)
    g: np.ndarray       # dtheta = g @ q
    tip: int            # index of the tip deflection DOF
    crack_node: int     # index (into nodes) of the crack node

    @property
    def ndof(self):
        return self.M.shape[0]


def element_matrices(h):
    """Hermite-cubic beam element stiffness and mass matrices, DOFs (w1, t1, w2, t2)."""
    k = np.array([[12, 6 * h, -12, 6 * h],
                  [6 * h, 4 * h**2, -6 * h, 2 * h**2],
                  [-12, -6 * h, 12, -6 * h],
                  [6 * h, 2 * h**2, -6 * h, 4 * h**2]]) / h**3
    m = np.array([[156, 22 * h, 54, -13 * h],
                  [22 * h, 4 * h**2, 13 * h, -3 * h**2],
                  [54, 13 * h, 156, -22 * h],
                  [-13 * h, -3 * h**2, -22 * h, 4 * h**2]]) * h / 420
    return k, m


def build_mesh(n_elem, x_c, n_left=None):
    """Assemble M, K and g for n_elem elements with a node exactly at x_c.

    The left segment [0, x_c] gets n_left uniform elements and the right
    segment gets n_elem - n_left. By default n_left = round(n_elem * x_c).
    """
    if not 0.0 < x_c < 1.0:
        raise ValueError("x_c must lie strictly inside (0, 1)")
    if n_left is None:
        n_left = int(round(n_elem * x_c))
    n_left = min(max(n_left, 1), n_elem - 1)
    n_right = n_elem - n_left
    nodes = np.concatenate([np.linspace(0.0, x_c, n_left + 1),
                            np.linspace(x_c, 1.0, n_right + 1)[1:]])
    c = n_left                                   # crack node index

    # Global DOFs before applying the clamp: w_i -> 2i, theta_i -> 2i+1,
    # plus one extra DOF (theta_c^+) appended at the end.
    n_full = 2 * (n_elem + 1) + 1
    theta_plus = n_full - 1
    M = np.zeros((n_full, n_full))
    K = np.zeros((n_full, n_full))
    for e in range(n_elem):
        h = nodes[e + 1] - nodes[e]
        ke, me = element_matrices(h)
        dofs = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        if e == c:                               # first element right of the crack
            dofs[1] = theta_plus
        idx = np.ix_(dofs, dofs)
        K[idx] += ke
        M[idx] += me

    g = np.zeros(n_full)
    g[theta_plus] = 1.0
    g[2 * c + 1] = -1.0

    keep = np.arange(2, n_full)                  # clamp: w_0 = theta_0 = 0
    return BeamMesh(nodes=nodes,
                    M=M[np.ix_(keep, keep)],
                    K=K[np.ix_(keep, keep)],
                    g=g[keep],
                    tip=2 * n_elem - 2,
                    crack_node=c)


def tip_load(mesh, amplitude=1.0):
    """Load vector of a point force at the tip."""
    f = np.zeros(mesh.ndof)
    f[mesh.tip] = amplitude
    return f


def nodal_values(mesh, w, dw_left, dw_right=None):
    """Interpolate a continuous field into DOFs: w(x) and w'(x) at the nodes.

    dw_left / dw_right give w' on the left / right of the crack (the slope may jump).
    """
    if dw_right is None:
        dw_right = dw_left
    q = np.zeros(mesh.ndof + 2)
    x = mesh.nodes
    c = mesh.crack_node
    for i, xi in enumerate(x):
        q[2 * i] = w(xi)
        q[2 * i + 1] = dw_left(xi) if i <= c else dw_right(xi)
    q[-1] = dw_right(x[c])
    return q[2:]


def uniform_load(mesh, amplitude=1.0):
    """Consistent load vector of a uniform distributed load f(x) = amplitude."""
    n_full = mesh.ndof + 2
    f = np.zeros(n_full)
    x, c = mesh.nodes, mesh.crack_node
    for e in range(len(x) - 1):
        h = x[e + 1] - x[e]
        fe = amplitude * h / 2 * np.array([1.0, h / 6, 1.0, -h / 6])
        dofs = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        if e == c:
            dofs[1] = n_full - 1
        f[dofs] += fe
    return f[2:]
