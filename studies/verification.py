"""Verification: convergence rates and comparison with exact solutions.

Produces (in report/figures/):
  verify_space.pdf   spatial convergence (frequencies vs exact; breathing response vs fine mesh)
  verify_time.pdf    temporal convergence (linear limit vs exact; breathing response vs small dt)
  verify_exact.pdf   tip response vs the exact solution in the two linear limits
  verify_energy.pdf  energy history: trapezoidal vs BDF2 on the breathing crack
and results/verification.json with the numbers quoted in the report.

Run from the repository root:  python -m studies.verification
"""
import json

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh

from crackbeam import CrackParams, build_mesh, nodal_values, simulate, analytic
from studies.common import (save, release, DATA_DIR, N_ELEM, DT,
                            SERIES, BLUE, ORANGE, AQUA, INK2, log_xticks, sci)

X_C, KAPPA = 0.25, 5.0          # crack used throughout the verification
T_END = 10.0


def fe_frequencies(mesh, kappa, n_modes=3):
    """Natural frequencies of the linear semi-discrete system (crack open or rigid)."""
    if np.isinf(kappa):
        # Rigid crack: tie theta_c^+ to theta_c^- with q = T r.
        plus, minus = np.argmax(mesh.g), np.argmin(mesh.g)
        T = np.delete(np.eye(mesh.ndof), plus, axis=1)
        T[plus, minus - (minus > plus)] = 1.0
        K, M = T.T @ mesh.K @ T, T.T @ mesh.M @ T
    else:
        K, M = mesh.K + kappa * np.outer(mesh.g, mesh.g), mesh.M
    return np.sqrt(eigh(K, M, eigvals_only=True, subset_by_index=[0, n_modes - 1]))


def modal_ic(mesh, kappa, amps):
    """Initial deflection that is a sum of exact modes; returns (q0, exact tip(t))."""
    om = analytic.frequencies(X_C, kappa, len(amps))
    q0 = np.zeros(mesh.ndof)
    for a, w in zip(amps, om):
        phi, dl, dr = analytic.mode_shape(X_C, kappa, w)
        q0 += a * nodal_values(mesh, phi, dl, dr)
    exact = lambda t: sum(a * np.cos(w * t) for a, w in zip(amps, om))  # phi_j(1) = 1
    return q0, exact


def rate(h, e):
    """Least-squares slope of log(e) vs log(h)."""
    return np.polyfit(np.log(h), np.log(e), 1)[0]


def slope_guide(ax, x, e, order, label):
    x = np.array([x[0], x[-1]])
    ax.loglog(x, e * (x / x[0]) ** order, ":", color=INK2, lw=1)
    ax.annotate(label, (x[-1], e * (x[-1] / x[0]) ** order), color=INK2, fontsize=8,
                xytext=(4, 0), textcoords="offset points", va="center")


def main():
    out = {}
    amps = [0.1, 0.02]                     # two-mode initial condition
    p_open = CrackParams(X_C, KAPPA, KAPPA)
    p_intact = CrackParams(X_C, np.inf, np.inf)
    p_breath = CrackParams(X_C, KAPPA, np.inf)

    # ---------------- space ----------------
    print("space: frequencies")
    Ns = np.array([4, 8, 16, 32])
    freq_err = {}
    for name, kappa in [("open", KAPPA), ("intact", np.inf)]:
        exact = analytic.frequencies(X_C, kappa, 3)
        errs = np.array([np.abs(fe_frequencies(build_mesh(N, X_C), kappa) - exact) / exact
                         for N in Ns])
        freq_err[name] = errs
        out[f"freq_rate_{name}"] = [rate(1 / Ns[:3], errs[:3, j]) for j in range(3)]
        out[f"freq_exact_{name}"] = exact.tolist()

    print("space: breathing response vs fine mesh")
    ref = release(p_breath, n_elem=128, dt=DT, t_end=T_END)
    Ns_b = np.array([5, 10, 20, 40])
    space_err = np.array([np.max(np.abs(release(p_breath, n_elem=N, dt=DT, t_end=T_END).tip
                                        - ref.tip)) for N in Ns_b])
    out["space_rate_breathing"] = rate(1 / Ns_b, space_err)
    out["space_err_breathing"] = dict(zip(map(int, Ns_b), space_err.tolist()))
    amp = np.max(np.abs(ref.tip))

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for j in range(3):
        ax[0].loglog(Ns, freq_err["open"][:, j], "o-", color=SERIES[j], ms=4,
                     label=f"mode {j + 1}")
        ax[0].loglog(Ns, freq_err["intact"][:, j], "s--", color=SERIES[j], ms=4, mfc="white")
    slope_guide(ax[0], Ns[:3], 3e-4, -4, r"$h^4$")
    ax[0].set(xlabel="elements $N$", ylabel=r"$|\omega_h-\omega|/\omega$",
              title="(a) natural frequencies vs exact")
    ax[0].legend(loc="upper right", title="filled: open, hollow: intact",
                 title_fontsize=7)
    ax[1].loglog(Ns_b, space_err / amp, "o-", color=BLUE, ms=4)
    slope_guide(ax[1], Ns_b, 2 * space_err[0] / amp, -4, r"$h^4$")
    ax[1].set(xlabel="elements $N$", ylabel=r"$\max_t|w_h-w_{\rm ref}|\,/\,\max|w|$",
              title="(b) breathing response vs $N=128$")
    log_xticks(ax[0], Ns)
    log_xticks(ax[1], Ns_b)
    fig.tight_layout()
    save(fig, "verify_space")

    # ---------------- time ----------------
    print("time: linear limit vs exact solution")
    mesh = build_mesh(32, X_C)
    q0, exact = modal_ic(mesh, KAPPA, amps)
    dts = np.array([0.004, 0.002, 0.001, 0.0005, 0.00025])
    lin_err = {}
    for scheme in ("bdf2", "trap"):
        e = []
        for dt in dts:
            s = simulate(mesh, p_open, q0, 0 * q0, dt, T_END, scheme=scheme)
            e.append(np.max(np.abs(s.tip - exact(s.t))))
        lin_err[scheme] = np.array(e)
        out[f"time_rate_linear_{scheme}"] = rate(dts, lin_err[scheme])

    print("time: breathing response vs small dt")
    dt_ref = 6.25e-5
    ref = release(p_breath, dt=dt_ref, t_end=T_END)
    dts_b = np.array([0.008, 0.004, 0.002, 0.001, 0.0005])
    time_err = []
    for dt in dts_b:
        s = release(p_breath, dt=dt, t_end=T_END)
        time_err.append(np.max(np.abs(s.tip - ref.tip[::int(round(dt / dt_ref))])))
    time_err = np.array(time_err)
    out["time_rate_breathing"] = rate(dts_b, time_err)
    out["time_err_breathing"] = dict(zip(map(float, dts_b), time_err.tolist()))
    amp = np.max(np.abs(ref.tip))
    out["chosen"] = {"N": N_ELEM, "dt": DT,
                     "rel_space_err": float(np.interp(N_ELEM, Ns_b, space_err) / amp),
                     "rel_time_err": float(time_err[dts_b == DT][0] / amp)}

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax[0].loglog(dts, lin_err["bdf2"], "o-", color=BLUE, ms=4, label="BDF2")
    ax[0].loglog(dts, lin_err["trap"], "s-", color=ORANGE, ms=4, label="trapezoidal")
    slope_guide(ax[0], dts, lin_err["bdf2"][0] * 0.5, 2, r"$\Delta t^2$")
    ax[0].set(xlabel=r"$\Delta t$", ylabel=r"$\max_t|w_h(1,t)-w(1,t)|$",
              title="(a) linear limit vs exact solution")
    ax[0].legend()
    ax[1].loglog(dts_b, time_err / amp, "o-", color=BLUE, ms=4, label="BDF2")
    slope_guide(ax[1], dts_b, time_err[0] / amp * 0.5, 2, r"$\Delta t^2$")
    slope_guide(ax[1], dts_b, time_err[0] / amp * 2, 1, r"$\Delta t$")
    ax[1].set(xlabel=r"$\Delta t$", ylabel=r"$\max_t|w_h-w_{\rm ref}|\,/\,\max|w|$",
              title=r"(b) breathing response vs $\Delta t=6.25\times10^{-5}$")
    log_xticks(ax[0], dts)
    log_xticks(ax[1], dts_b)
    fig.tight_layout()
    save(fig, "verify_time")

    # ---------------- exact-solution overlay ----------------
    print("exact-solution overlay")
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=True)
    for a, (name, kappa, p) in zip(ax, [("intact beam", np.inf, p_intact),
                                        (rf"always-open crack, $\kappa={KAPPA:g}$", KAPPA, p_open)]):
        mesh = build_mesh(N_ELEM, X_C)
        q0, exact = modal_ic(mesh, kappa, amps)
        s = simulate(mesh, p, q0, 0 * q0, DT, T_END)
        tt = np.linspace(0, T_END, 2000)
        err = float(np.max(np.abs(s.tip - exact(s.t))))
        a.plot(tt, exact(tt), color=INK2, lw=3, alpha=0.35, label="exact")
        a.plot(s.t[::80], s.tip[::80], "o", color=BLUE, ms=2.5, label="BDF2 + FE")
        a.set(xlabel="$t$", title=f"{name}\nmax error {sci(err)}")
        out[f"exact_err_{'intact' if np.isinf(kappa) else 'open'}"] = err
    ax[0].set_ylabel("tip deflection $w(1,t)$")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "verify_exact")

    # ---------------- energy: trapezoidal vs BDF2 ----------------
    print("energy")
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for dt, c in [(4e-3, BLUE), (1e-3, AQUA)]:
        s = release(p_breath, dt=dt, t_end=T_END)
        ax.plot(s.t, s.energy / s.energy[0], color=c, label=rf"BDF2, $\Delta t={dt:g}$")
        out[f"energy_loss_bdf2_{dt:g}"] = float(1 - s.energy[-1] / s.energy[0])
    with np.errstate(all="ignore"):
        s = release(p_breath, dt=1e-3, t_end=T_END, scheme="trap")
    E = s.energy / s.energy[0]
    stop = np.argmax(~np.isfinite(E) | (E > 3)) or len(E)
    ax.plot(s.t[:stop], E[:stop], color=ORANGE, label=r"trapezoidal, $\Delta t=0.001$")
    ax.set(xlabel="$t$", ylabel="$E(t)/E(0)$", ylim=(0.98, 1.10))
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "verify_energy")

    with open(DATA_DIR / "verification.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
