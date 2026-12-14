"""Crack identification by shooting on the forward IBVP.

Unknown crack parameters p (for example log kappa_open and x_c) are found by
minimising the least-squares misfit between the simulated tip deflection and
measured tip data. Every residual evaluation is one forward IBVP solve, and
p is updated by Gauss-Newton with a finite-difference Jacobian and a simple
step-halving safeguard.
"""
import numpy as np


def gauss_newton(residual, p0, lower, upper, tol=1e-8, max_iter=30, fd_step=1e-6):
    """Minimise 0.5*||residual(p)||^2 subject to box bounds lower <= p <= upper.

    Returns (p, history), where history holds (p, cost) at each iteration.
    """
    p = np.clip(np.asarray(p0, dtype=float), lower, upper)
    r = residual(p)
    cost = 0.5 * r @ r
    history = [(p.copy(), cost)]
    for _ in range(max_iter):
        J = np.empty((r.size, p.size))
        for j in range(p.size):
            dp = fd_step * max(1.0, abs(p[j]))
            e = np.zeros_like(p)
            e[j] = dp
            J[:, j] = (residual(p + e) - r) / dp
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        lam = 1.0
        while lam > 1e-4:                              # step halving
            p_try = np.clip(p + lam * step, lower, upper)
            r_try = residual(p_try)
            cost_try = 0.5 * r_try @ r_try
            if cost_try < cost:
                break
            lam *= 0.5
        else:
            break                                      # no decrease: converged
        converged = np.max(np.abs(p_try - p) / np.maximum(1.0, np.abs(p))) < tol
        p, r, cost = p_try, r_try, cost_try
        history.append((p.copy(), cost))
        if converged:
            break
    return p, history
