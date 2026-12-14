"""Time marching of the semi-discrete breathing-crack beam.

Semi-discrete system (method of lines), y = (q, v):

    q' = v,    M v' = F(t) - C v - K q - s(g @ q) g,    C = c M

Two from-scratch integrators are provided (no library time integrator is used):

* "bdf2" (default): second-order backward differentiation formula, started with
  one backward-Euler step. It is A-stable and L-stable, so the stiff,
  unresolved modes excited when the crack switches are damped.
* "trap": trapezoidal rule. It is A-stable but not L-stable (|R(inf)| = 1).
  We keep it only to show why it fails on the breathing crack.

For either scheme, eliminating v_{n+1} leaves one algebraic equation per step,

    A q_{n+1} + s(g @ q_{n+1}) g = b_n,

whose only nonlinearity is the scalar bilinear law s. A is SPD and s is
monotone, so this equation has exactly one solution, and BilinearSolver finds
it exactly (no Newton iterations).
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .model import CrackParams, BeamMesh


class BilinearSolver:
    """Exact solver for  A q + s(g @ q) g = b  with A SPD and s bilinear.

    s(delta) = k_open * delta for delta > 0 and k_closed * delta otherwise
    (k_closed may be inf, meaning delta = 0 and s is a Lagrange multiplier).

    Write q = A^{-1} b - s z with z = A^{-1} g. Then delta = g @ q satisfies the
    scalar equation  delta + alpha s(delta) = beta  with alpha = g @ z > 0 and
    beta = g @ A^{-1} b. The left side is strictly increasing in delta, so delta
    has the sign of beta, which tells us which branch (open or closed) is active.
    """

    def __init__(self, A, g, k_open, k_closed):
        self.fac = cho_factor(A)
        self.g = g
        self.z = cho_solve(self.fac, g)
        self.alpha = g @ self.z
        self.k_open = k_open
        self.k_closed = k_closed

    def solve(self, b):
        """Return (q, delta, s): the state, the crack opening, the crack moment."""
        q0 = cho_solve(self.fac, b)
        beta = self.g @ q0
        k = self.k_open if beta > 0 else self.k_closed
        if np.isinf(k):                       # rigid branch: delta = 0 exactly
            delta, s = 0.0, beta / self.alpha
        else:
            delta = beta / (1.0 + self.alpha * k)
            s = k * delta
        return q0 - s * self.z, delta, s


def static_deflection(mesh: BeamMesh, params: CrackParams, load):
    """Solve the static problem K q + s(g @ q) g = load.

    K alone is singular (without its spring the crack is a hinge), so we move
    kappa_open * g g^T to the left side and use the shifted law
    s - kappa_open * delta, which is still monotone.
    """
    ko, kc = params.kappa_open, params.kappa_closed
    solver = BilinearSolver(mesh.K + ko * np.outer(mesh.g, mesh.g), mesh.g, 0.0, kc - ko)
    return solver.solve(load)[0]


def crack_energy(params, dtheta):
    """Strain energy stored in the crack spring."""
    k = params.kappa_open if dtheta > 0 else params.kappa_closed
    return 0.0 if (dtheta == 0.0 or np.isinf(k)) else 0.5 * k * dtheta**2


@dataclass
class Solution:
    t: np.ndarray        # time levels
    tip: np.ndarray      # tip deflection w(1, t)
    dtheta: np.ndarray   # crack opening (slope jump)
    moment: np.ndarray   # crack moment
    energy: np.ndarray   # total mechanical energy (kinetic + bending + crack)
    q: np.ndarray = None  # optional snapshots, shape (n_saved, ndof)
    t_saved: np.ndarray = None


def simulate(mesh: BeamMesh, params: CrackParams, q0, v0, dt, t_end,
             force=None, scheme="bdf2", save_every=0):
    """March the IBVP from (q0, v0) to t_end.

    force: optional callable t -> load vector F(t) (default: free vibration).
    scheme: "bdf2" (default) or "trap".
    save_every: store the full state every this many steps (0 = never).
    """
    n_steps = int(round(t_end / dt))
    M, K, g = mesh.M, mesh.K, mesh.g
    C = params.damping * M
    ko, kc = params.kappa_open, params.kappa_closed
    zero = np.zeros(mesh.ndof)
    F = force if force is not None else (lambda t: zero)

    t = dt * np.arange(n_steps + 1)
    out = {k: np.empty(n_steps + 1) for k in ("tip", "dtheta", "moment", "energy")}
    saved, t_saved = [], []

    def record(n, q, v, dth, s):
        out["tip"][n], out["dtheta"][n], out["moment"][n] = q[mesh.tip], dth, s
        out["energy"][n] = 0.5 * v @ M @ v + 0.5 * q @ K @ q + crack_energy(params, dth)
        if save_every and n % save_every == 0:
            saved.append(q.copy())
            t_saved.append(t[n])

    q, v = q0.astype(float).copy(), v0.astype(float).copy()
    dth = g @ q
    s = initial_moment(mesh, params, q, v, F(0.0))
    record(0, q, v, dth, s)

    if scheme == "trap":
        A = 4.0 / dt**2 * M + 2.0 / dt * C + K
        solver = BilinearSolver(A, g, ko, kc)
        for n in range(n_steps):
            b = (F(t[n]) + F(t[n + 1]) + (4.0 / dt**2 * M + 2.0 / dt * C - K) @ q
                 + 4.0 / dt * (M @ v) - s * g)
            q_new, dth, s = solver.solve(b)
            v = 2.0 / dt * (q_new - q) - v
            q = q_new
            record(n + 1, q, v, dth, s)

    elif scheme == "bdf2":
        # Step 1: backward Euler,  (M/dt^2 + C/dt + K) q1 + s g = F1 + M(q0/dt^2 + v0/dt) + C q0/dt
        be = BilinearSolver(M / dt**2 + C / dt + K, g, ko, kc)
        b = F(t[1]) + M @ (q / dt**2 + v / dt) + C @ q / dt
        q_new, dth, s = be.solve(b)
        q_old, v_old = q, v
        q, v = q_new, (q_new - q) / dt
        record(1, q, v, dth, s)
        # Steps n >= 2: BDF2 with gamma = 2 dt / 3,
        #   q_{n+1} = qhat + gamma v_{n+1},   M v_{n+1} = M vhat + gamma (F - C v - K q - s g)_{n+1}
        gam = 2.0 * dt / 3.0
        solver = BilinearSolver(M / gam**2 + C / gam + K, g, ko, kc)
        for n in range(1, n_steps):
            qhat = (4.0 * q - q_old) / 3.0
            vhat = (4.0 * v - v_old) / 3.0
            b = F(t[n + 1]) + M @ (qhat / gam**2 + vhat / gam) + C @ qhat / gam
            q_new, dth, s = solver.solve(b)
            q_old, v_old = q, v
            q, v = q_new, (q_new - qhat) / gam
            record(n + 1, q, v, dth, s)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")

    return Solution(t, out["tip"], out["dtheta"], out["moment"], out["energy"],
                    np.array(saved) if saved else None,
                    np.array(t_saved) if saved else None)


def initial_moment(mesh, params, q, v, f):
    """Crack moment at t = 0 (only the trapezoidal rule needs it).

    Open or finite stiffness: s = k * dtheta. Rigid closed crack: s is the
    Lagrange multiplier that keeps g @ q'' = 0 in  M q'' = f - C v - K q - s g.
    """
    dth = mesh.g @ q
    k = params.kappa_open if dth > 0 else params.kappa_closed
    if not np.isinf(k):
        return k * dth
    Minv_g = np.linalg.solve(mesh.M, mesh.g)
    r = f - params.damping * (mesh.M @ v) - mesh.K @ q
    return (Minv_g @ r) / (Minv_g @ mesh.g)
