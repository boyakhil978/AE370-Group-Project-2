"""Results, part 1: how does a breathing crack change the cantilever's free response?

Produces (in report/figures/):
  dyn_response.pdf   tip response and spectrum: intact vs always-open vs breathing
  dyn_frequency.pdf  effective frequency vs crack stiffness for three crack locations
  dyn_maps.pdf       frequency drop and second-harmonic content over (x_c, kappa)
and results/dynamics.npz (swept data) and results/dynamics.json (numbers quoted in the report).

Run from the repository root:  python -m studies.dynamics
"""
import json

import numpy as np
import matplotlib.pyplot as plt

from crackbeam import CrackParams, analytic
from studies.common import (save, release, mean_frequency, harmonic_amplitudes,
                            bilinear_frequency, DATA_DIR, BLUE, ORANGE, AQUA, INK, INK2,
                            SEQ_CMAP, log_xticks)

RESOLUTION = 5e-4                                        # smallest frequency drop we trust
OMEGA_INTACT = analytic.frequencies(0.5, np.inf, 1)[0]   # 3.516, independent of x_c


def breathing_measures(x_c, kappa, t_end=40.0):
    """Effective frequency and harmonic ratios of the breathing response."""
    s = release(CrackParams(x_c, kappa), t_end=t_end)
    w = mean_frequency(s.t, s.tip)
    a = harmonic_amplitudes(s.t, s.tip, w)
    return w, a[1] / a[0], a[2] / a[0]


def figure_response():
    x_c, kappa = 0.25, 2.0
    runs = {"intact": CrackParams(x_c, 1e8, 1e8),
            "always open": CrackParams(x_c, kappa, kappa),
            "breathing": CrackParams(x_c, kappa, np.inf)}
    colors = {"intact": INK2, "always open": ORANGE, "breathing": BLUE}
    sols = {k: release(p, t_end=80.0) for k, p in runs.items()}

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
    s = sols["breathing"]
    t_show = 8.0
    m = s.t <= t_show
    open_ = (s.dtheta > 0) & m
    ax[0].fill_between(s.t[m], -1.1, 1.1, where=open_[m], color=BLUE, alpha=0.08, lw=0,
                       label="crack open")
    for k, sol in sols.items():
        ax[0].plot(sol.t[m], sol.tip[m] / sol.tip[0], color=colors[k], label=k,
                   lw=1.2 if k == "intact" else 1.5, ls="--" if k == "intact" else "-")
    ax[0].set(xlabel="$t$", ylabel=r"$w(1,t)\,/\,w(1,0)$", xlim=(0, t_show), ylim=(-1.1, 1.1),
              title=rf"(a) release from uniform load, $x_c={x_c}$, $\kappa={kappa:g}$")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.33, -0.08))

    for k in ("always open", "breathing"):
        sol = sols[k]
        y = sol.tip - sol.tip.mean()
        win = np.hanning(len(y))
        Y = np.abs(np.fft.rfft(y * win)) / win.sum() * 2
        om = 2 * np.pi * np.fft.rfftfreq(len(y), sol.t[1] - sol.t[0])
        ax[1].semilogy(om, Y / Y.max(), color=colors[k], label=k)
    wb = mean_frequency(s.t, s.tip)
    for j in (1, 2, 3, 4):
        ax[1].axvline(j * wb, color=INK2, lw=0.6, ls=":")
        ax[1].text(j * wb, 1.6, rf"{j}$\omega_b$" if j > 1 else r"$\omega_b$",
                   ha="center", fontsize=7, color=INK2)
    ax[1].set(xlabel=r"angular frequency $\omega$", ylabel="normalised amplitude",
              xlim=(0, 25), ylim=(1e-4, 3), title="(b) tip spectrum")
    ax[1].legend(loc="center right", fontsize=7)
    fig.tight_layout()
    save(fig, "dyn_response")
    a = harmonic_amplitudes(s.t, s.tip, wb)
    return {"x_c": x_c, "kappa": kappa, "omega_b": wb,
            "closed_over_open_peak": float(-s.tip.min() / s.tip.max()),
            "A2_over_A1": float(a[1] / a[0]), "A3_over_A1": float(a[2] / a[0])}


def figure_frequency():
    errs = {}
    x_cs = [0.1, 0.3, 0.5]
    kappas = np.geomspace(0.5, 200, 12)
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.4), sharey=True)
    for ax, x_c in zip(axes, x_cs):
        w_open = np.array([analytic.frequencies(x_c, k, 1, b_max=3.0)[0] for k in kappas])
        w_br = np.array([breathing_measures(x_c, k)[0] for k in kappas])
        w_bl = bilinear_frequency(w_open, OMEGA_INTACT)
        ax.semilogx(kappas, w_open / OMEGA_INTACT, color=ORANGE, label="always open (exact)")
        ax.semilogx(kappas, w_br / OMEGA_INTACT, "o-", color=BLUE, ms=4,
                    label="breathing (simulated)")
        ax.semilogx(kappas, w_bl / OMEGA_INTACT, "x", color=INK, ms=4, mew=0.9, zorder=3,
                    label="bilinear estimate")
        err = np.max(np.abs(w_br - w_bl) / w_br)
        errs[str(x_c)] = float(err)
        print(f"  x_c={x_c}: max |breathing - bilinear| / breathing = {err:.4f}")
        ax.set(xlabel=r"crack stiffness $\kappa$", title=rf"$x_c={x_c}$")
        log_xticks(ax, [1, 10, 100])
    axes[0].set_ylabel(r"$\omega\,/\,\omega_{\rm intact}$")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, "dyn_frequency")
    return errs


def signed_second_harmonic(t, y, omega):
    """A2/A1 with the sign of the 2nd harmonic relative to the fundamental's phase.

    For y = A1 cos(wt + p) + A2 cos(2wt + 2p + phi) this returns (A2/A1) e^{i phi};
    phi = 0 or pi means the harmonic is locked in or out of phase.
    """
    period = 2 * np.pi / omega
    m = t <= t[0] + int((t[-1] - t[0]) // period) * period
    tt, yy = t[m], y[m] - y[m].mean()
    win = np.hanning(len(tt))
    c1, c2 = (np.trapezoid(yy * win * np.exp(-1j * k * omega * tt), tt) for k in (1, 2))
    return c2 / c1**2 * abs(c1)


def midspan_check(kappa=2.0):
    """Second harmonic near midspan: sign change and mesh/step independence."""
    rows = []
    for x_c in (0.35, 0.45, 0.5, 0.55, 0.65):
        row = {"x_c": x_c}
        for n, dt in ((20, 1e-3), (40, 5e-4)):
            s = release(CrackParams(x_c, kappa), n_elem=n, dt=dt, t_end=30.0)
            r = signed_second_harmonic(s.t, s.tip, mean_frequency(s.t, s.tip))
            row[f"signed_A2_over_A1_N{n}"] = float(r.real)
            row[f"imag_part_N{n}"] = float(r.imag)
        rows.append(row)
        print(f"  x_c={x_c}: {row}")
    return rows


def figure_maps():
    x_cs = np.linspace(0.1, 0.9, 9)
    kappas = np.geomspace(0.5, 200, 10)
    path = DATA_DIR / "dynamics.npz"
    if path.exists() and np.allclose(np.load(path)["x_c"], x_cs) \
            and np.allclose(np.load(path)["kappa"], kappas):
        d = np.load(path)
        drop, drop_open, h2 = d["drop"], d["drop_open"], d["h2"]
        print("  loaded cached sweep from results/dynamics.npz")
    else:
        drop = np.empty((len(kappas), len(x_cs)))
        drop_open = np.empty_like(drop)
        h2 = np.empty_like(drop)
        for j, x_c in enumerate(x_cs):
            for i, k in enumerate(kappas):
                w, r2, _ = breathing_measures(x_c, k, t_end=30.0)
                drop[i, j] = 1 - w / OMEGA_INTACT
                drop_open[i, j] = 1 - analytic.frequencies(x_c, k, 1, b_max=3.0)[0] / OMEGA_INTACT
                h2[i, j] = r2
            print(f"  x_c = {x_c:.1f} done")
        np.savez(path, x_c=x_cs, kappa=kappas, drop=drop, drop_open=drop_open, h2=h2)

    # The zero-crossing frequency estimate resolves drops down to about 0.02%;
    # cells where the crack changes the frequency by less than RESOLUTION are masked.
    resolved = drop_open > RESOLUTION
    cmap = plt.get_cmap(SEQ_CMAP).copy()
    cmap.set_bad("#eeeeee")

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for a, Z, title, levels in [
            (ax[0], 100 * drop, r"(a) breathing frequency drop $1-\omega_b/\omega_{\rm intact}$ (%)",
             [0.1, 0.3, 1, 3, 10, 30]),
            (ax[1], 100 * h2, r"(b) second harmonic $A_2/A_1$ (%)", [0.3, 1, 3, 10])]:
        Z = np.where(resolved, Z, np.nan)
        pc = a.pcolormesh(x_cs, kappas, Z, cmap=cmap, shading="nearest",
                          norm=plt.matplotlib.colors.LogNorm(vmin=1e-2, vmax=np.nanmax(Z)))
        cs = a.contour(x_cs, kappas, Z, levels=levels, colors=INK2, linewidths=0.7)
        a.clabel(cs, fmt="%g", fontsize=7)
        a.set(yscale="log", xlabel="crack location $x_c$", title=title)
        a.grid(False)
        fig.colorbar(pc, ax=a, pad=0.02)
    ax[0].set_ylabel(r"crack stiffness $\kappa$")
    fig.tight_layout()
    save(fig, "dyn_maps")
    return x_cs, kappas, drop, drop_open, h2


def main():
    out = {}
    print("response"); out["response"] = figure_response()
    print("frequency"); out["bilinear_max_rel_error"] = figure_frequency()
    print("maps"); x_cs, kappas, drop, drop_open, h2 = figure_maps()
    # The breathing/open drop ratio is only meaningful where both drops are well
    # above the ~0.02% resolution of the frequency estimate; we quote it at 0.5%.
    for thr in (RESOLUTION, 5e-3):
        ratio = (drop / drop_open)[drop_open > thr]
        out[f"drop_ratio_open_drop_above_{thr:g}"] = [float(ratio.min()), float(ratio.max())]
    j5 = np.argmin(np.abs(x_cs - 0.5))
    out["max_A2_over_A1_at_midspan"] = float(h2[:, j5].max())
    out["max_A2_over_A1"] = float(h2.max())
    print("midspan second-harmonic check"); out["midspan_check"] = midspan_check()
    with open(DATA_DIR / "dynamics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
