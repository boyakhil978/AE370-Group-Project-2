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

from crackbeam import (CrackParams, build_mesh, nodal_values, simulate, analytic,
                       static_deflection, uniform_load)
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


def stability_figure(mesh, out):
    """Stability regions of RK4, trapezoidal and BDF2 with the dt*lambda of our system."""
    lam = np.sqrt(eigh(mesh.K + KAPPA * np.outer(mesh.g, mesh.g), mesh.M, eigvals_only=True))
    out["stiffness_ratio_N20"] = float(lam[-1] / lam[0])
    out["omega_max_N20"] = float(lam[-1])
    out["rk4_dt_limit_N20"] = float(2.83 / lam[-1])
    x, y = np.meshgrid(np.linspace(-5, 3, 600), np.linspace(-4, 4, 600))
    w = x + 1j * y
    rk4 = np.abs(1 + w + w**2 / 2 + w**3 / 6 + w**4 / 24)
    trap = np.abs((1 + w / 2) / (1 - w / 2))
    # BDF2: largest root of (3 - 2w) z^2 - 4 z + 1 = 0
    disc = np.sqrt(4 - (3 - 2 * w) + 0j)
    bdf2 = np.maximum(np.abs((2 + disc) / (3 - 2 * w)), np.abs((2 - disc) / (3 - 2 * w)))

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.8), gridspec_kw={"width_ratios": [1, 1.3]})
    ax[0].contourf(x, y, (bdf2 <= 1).astype(float), levels=[0.5, 1.5], colors=[BLUE], alpha=0.12)
    ax[0].contour(x, y, bdf2, levels=[1], colors=[BLUE], linewidths=1.2)
    ax[0].contour(x, y, rk4, levels=[1], colors=[ORANGE], linewidths=1.2)
    ax[0].axvline(0, color=AQUA, lw=1.2)                 # trapezoidal boundary = imaginary axis
    ax[0].plot(np.zeros(8), DT * lam[:8], "o", color=INK2, ms=3)
    ax[0].annotate(r"$\Delta t\lambda_j$, modes 1-8", (0, DT * lam[7]), xytext=(6, -4),
                   textcoords="offset points", fontsize=7, color=INK2)
    ax[0].text(-4.6, 3.2, "BDF2 stable\n(outside blue curve)", fontsize=7, color=BLUE)
    ax[0].text(-2.6, -0.4, "RK4", fontsize=7, color=ORANGE)
    ax[0].text(0.15, -3.6, r"trapezoidal: Re$\,w\leq0$", fontsize=7, color=AQUA)
    ax[0].set(xlabel=r"Re $w$", ylabel=r"Im $w$", title=r"(a) stability regions, $w=\Delta t\lambda$",
              aspect="equal")
    ax[0].grid(False)

    theta = np.geomspace(1e-3, 1e2, 400)
    z = 1j * theta
    disc = np.sqrt(4 - (3 - 2 * z))
    bdf2_amp = np.maximum(np.abs((2 + disc) / (3 - 2 * z)), np.abs((2 - disc) / (3 - 2 * z)))
    rk4_amp = np.abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)
    ax[1].loglog(theta, bdf2_amp, color=BLUE, label="BDF2")
    ax[1].loglog(theta, np.ones_like(theta), color=AQUA, label="trapezoidal")
    ax[1].loglog(theta, rk4_amp, color=ORANGE, label="RK4")
    for j, lj in enumerate(DT * lam):
        ax[1].axvline(lj, color=INK2, lw=0.3, alpha=0.5)
    ax[1].axvline(DT * lam[0], color=INK2, lw=0.8, ls="--")
    ax[1].text(DT * lam[0] * 1.2, 0.012, r"mode 1", fontsize=7, color=INK2)
    ax[1].text(DT * lam[-1] / 1.2, 0.012, r"$\omega_{\max}$", fontsize=7, color=INK2, ha="right")
    ax[1].set(xlabel=r"$\theta=\omega\Delta t$", ylabel=r"$|\zeta|$ per step",
              ylim=(1e-2, 1e2), title=r"(b) on the imaginary axis, $N=20$, $\Delta t=10^{-3}$")
    ax[1].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "verify_stability")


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
    dts_b = np.array([0.008, 0.004, 0.002, 0.001, 0.0005])
    mesh = build_mesh(N_ELEM, X_C)

    def err_vs_ref(run):
        ref = run(dt_ref)
        e = [np.max(np.abs(run(dt).tip - ref.tip[::int(round(dt / dt_ref))])) for dt in dts_b]
        return np.array(e) / np.max(np.abs(ref.tip)), ref

    # (1) breathing, release from a uniform load (the production initial condition)
    time_err, ref = err_vs_ref(lambda dt: release(p_breath, dt=dt, t_end=T_END))
    breath_ref = ref
    # (2) breathing, smooth start: the exact first open-crack mode (crack initially open)
    q_mode, _ = modal_ic(mesh, KAPPA, [0.1])
    smooth_err, _ = err_vs_ref(lambda dt: simulate(mesh, p_breath, q_mode, 0 * q_mode, dt, T_END))
    # (3) linear (always-open) release, against the exact solution of the semi-discrete ODEs
    q_rel = static_deflection(mesh, p_open, uniform_load(mesh))
    lam, Phi = eigh(mesh.K + KAPPA * np.outer(mesh.g, mesh.g), mesh.M)
    modal = Phi.T @ mesh.M @ q_rel                      # M-orthonormal modal amplitudes
    exact_sd = lambda t: (Phi[mesh.tip] * modal) @ np.cos(np.outer(np.sqrt(lam), t))
    lin_rel_err = []
    for dt in dts_b:
        sol = simulate(mesh, p_open, q_rel, 0 * q_rel, dt, T_END)
        lin_rel_err.append(np.max(np.abs(sol.tip - exact_sd(sol.t))))
    lin_rel_err = np.array(lin_rel_err) / np.max(np.abs(q_rel[mesh.tip]))

    out["time_rate_breathing"] = rate(dts_b, time_err)
    out["time_rate_breathing_smooth_start"] = rate(dts_b, smooth_err)
    out["time_rate_linear_release_vs_exact_semidiscrete"] = rate(dts_b, lin_rel_err)
    out["time_err_breathing_rel"] = dict(zip(map(float, dts_b), time_err.tolist()))
    out["time_err_breathing_smooth_rel"] = dict(zip(map(float, dts_b), smooth_err.tolist()))
    out["time_err_linear_release_rel"] = dict(zip(map(float, dts_b), lin_rel_err.tolist()))
    out["chosen"] = {"N": N_ELEM, "dt": DT,
                     "rel_space_err": float(np.interp(N_ELEM, Ns_b, space_err)
                                            / np.max(np.abs(breath_ref.tip))),
                     "rel_time_err": float(time_err[dts_b == DT][0])}

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
    ax[0].loglog(dts, lin_err["bdf2"], "o-", color=BLUE, ms=4, label="BDF2")
    ax[0].loglog(dts, lin_err["trap"], "s-", color=ORANGE, ms=4, label="trapezoidal")
    slope_guide(ax[0], dts, lin_err["bdf2"][0] * 0.5, 2, r"$\Delta t^2$")
    ax[0].set(xlabel=r"$\Delta t$", ylabel=r"$\max_t|w_h(1,t)-w(1,t)|$",
              title="(a) smooth modal data vs exact solution")
    ax[0].legend()
    ax[1].loglog(dts_b, time_err, "o-", color=BLUE, ms=4, label="breathing, release")
    ax[1].loglog(dts_b, smooth_err, "^-", color=AQUA, ms=4, label="breathing, modal start")
    ax[1].loglog(dts_b, lin_rel_err, "s--", color=ORANGE, ms=4, mfc="white",
                 label="linear, release (vs exact ODE)")
    slope_guide(ax[1], dts_b, lin_rel_err[0] * 0.3, 2, r"$\Delta t^2$")
    slope_guide(ax[1], dts_b, time_err[0] * 2, 1, r"$\Delta t$")
    ax[1].set(xlabel=r"$\Delta t$", ylabel="max error / max$|w|$",
              title="(b) release and breathing cases")
    ax[1].legend(fontsize=6.5, loc="lower right")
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
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for dt, c in [(4e-3, BLUE), (1e-3, AQUA)]:
        s = release(p_breath, dt=dt, t_end=T_END)
        ax[0].plot(s.t, s.energy / s.energy[0], color=c, label=rf"BDF2, $\Delta t={dt:g}$")
    with np.errstate(all="ignore"):
        s = release(p_breath, dt=1e-3, t_end=T_END, scheme="trap")
    E = s.energy / s.energy[0]
    stop = np.argmax(~np.isfinite(E) | (E > 3)) or len(E)
    ax[0].plot(s.t[:stop], E[:stop], color=ORANGE, label=r"trapezoidal, $\Delta t=0.001$")
    ax[0].set(xlabel="$t$", ylabel="$E(t)/E(0)$", ylim=(0.98, 1.10),
              title="(a) energy history ($N=20$)")
    ax[0].legend(loc="upper left", fontsize=7)

    # Energy loss at t = 10 must vanish as dt -> 0 (the IBVP conserves energy when c = 0).
    dts_e = np.array([4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4, 6.25e-5])
    loss = []
    for dt in dts_e:
        s = breath_ref if dt == dt_ref else release(p_breath, dt=dt, t_end=T_END)
        loss.append(1 - s.energy[-1] / s.energy[0])
    loss = np.array(loss)
    out["energy_loss_bdf2"] = dict(zip(map(float, dts_e), loss.tolist()))
    out["energy_loss_rate"] = rate(dts_e, loss)
    ax[1].loglog(dts_e, loss, "o-", color=BLUE, ms=4)
    slope_guide(ax[1], dts_e, loss[0] * 2, 1, r"$\Delta t$")
    ax[1].set(xlabel=r"$\Delta t$", ylabel=r"$1-E(10)/E(0)$",
              title="(b) BDF2 energy loss vs $\\Delta t$")
    log_xticks(ax[1], dts_e[::2])
    fig.tight_layout()
    save(fig, "verify_energy")

    # Why the trapezoidal rule fails: number of crack switches and peak energy.
    print("trapezoidal diagnostics")
    diag = {}
    with np.errstate(all="ignore"):
        for scheme in ("bdf2", "trap"):
            for kc in (np.inf, 1e6, 1e3):
                s = release(CrackParams(X_C, KAPPA, kc), t_end=T_END, scheme=scheme)
                E = s.energy / s.energy[0]
                diag[f"{scheme}, kappa_closed={kc:g}"] = {
                    "switches": int(np.sum(np.diff(np.sign(s.dtheta)) != 0)),
                    "max_energy_ratio": float(np.max(E[np.isfinite(E)]))}
        # permanent constraint (no switching): intact beam from an exact mode
        q_int, _ = modal_ic(mesh, np.inf, [0.1])
        s = simulate(mesh, p_intact, q_int, 0 * q_int, DT, T_END, scheme="trap")
        diag["trap, permanently closed (no switching)"] = {
            "switches": 0, "max_abs_energy_drift": float(np.max(np.abs(s.energy / s.energy[0] - 1)))}
    out["trapezoidal_diagnostics"] = diag

    # Stability picture: semi-discrete eigenvalues times dt on the stability regions.
    print("stability regions")
    stability_figure(mesh, out)

    with open(DATA_DIR / "verification.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
