"""Results, part 2: identify the crack from tip-displacement data by shooting.

Synthetic "measurements" come from a finer simulation (N = 40, dt = dt/2) of a
breathing crack, with Gaussian noise added. We then fit (x_c, log kappa) with
Gauss-Newton shooting, using the production model (N = 20, dt = 1e-3), so the
data and the model are not the same discretization (no "inverse crime").
Each fit is done twice: with the breathing model, and with a linear
always-open model, to measure the bias that ignoring breathing introduces.

Produces (in report/figures/):
  id_landscape.pdf  misfit landscape and Gauss-Newton paths
  id_noise.pdf      identified parameters vs noise level, breathing vs linear model
and results/identification.json.

Run from the repository root:  python -m studies.identification
"""
import json

import numpy as np
import matplotlib.pyplot as plt

from crackbeam import CrackParams, identify
from studies.common import (save, release, DATA_DIR, N_ELEM, DT, BLUE, ORANGE, AQUA,
                            INK, INK2, SEQ_CMAP)

TRUE = dict(x_c=0.25, kappa=3.0)
T_END = 10.0
SAMPLE = 0.02                          # sampling interval of the "sensor"
LOWER = np.array([0.05, np.log(0.2)])  # bounds on p = (x_c, log kappa)
UPPER = np.array([0.95, np.log(500.0)])
RNG = np.random.default_rng(370)


def make_data():
    """Noise-free synthetic tip data from a finer discretization."""
    s = release(CrackParams(TRUE["x_c"], TRUE["kappa"]), n_elem=2 * N_ELEM, dt=DT / 2,
                t_end=T_END)
    stride = int(round(SAMPLE / (DT / 2)))
    return s.t[::stride], s.tip[::stride]


def model_tip(p, breathing=True):
    """Forward model: tip deflection at the sample times for p = (x_c, log kappa)."""
    x_c, kappa = p[0], np.exp(p[1])
    params = CrackParams(x_c, kappa, np.inf if breathing else kappa)
    s = release(params, t_end=T_END)
    return s.tip[::int(round(SAMPLE / DT))]


def model_grid(breathing):
    """Model tip outputs on a coarse (x_c, log kappa) grid, computed once and cached.

    The grid serves two purposes: plotting the misfit landscape and giving
    Gauss-Newton a global starting guess (the misfit has local minima).
    """
    path = DATA_DIR / f"id_grid_{'breathing' if breathing else 'linear'}.npz"
    x_cs = np.linspace(0.05, 0.95, 19)
    logk = np.linspace(np.log(0.5), np.log(200), 16)
    if path.exists():
        d = np.load(path)
        if np.allclose(d["x_c"], x_cs) and np.allclose(d["logk"], logk):
            return x_cs, logk, d["tips"]
    tips = np.array([[model_tip([x, lk], breathing) for x in x_cs] for lk in logk])
    np.savez(path, x_c=x_cs, logk=logk, tips=tips)
    return x_cs, logk, tips


def grid_start(data, grid):
    x_cs, logk, tips = grid
    J = np.sqrt(np.mean((tips - data) ** 2, axis=-1))
    i, j = np.unravel_index(np.argmin(J), J.shape)
    return np.array([x_cs[j], logk[i]]), J


def fit(data, p0, breathing=True):
    residual = lambda p: model_tip(p, breathing) - data
    p, hist = identify.gauss_newton(residual, p0, LOWER, UPPER, fd_step=1e-4, tol=1e-4,
                                    max_iter=20)
    r = residual(p)
    return p, hist, np.sqrt(np.mean(r**2))


def figure_landscape(t, clean, grid):
    print("landscape")
    x_cs, logk, _ = grid
    p_grid, J = grid_start(clean, grid)
    p_naive = np.array([0.5, np.log(20.0)])
    paths, ends = [], {}
    for name, p0 in (("naive start", p_naive), ("grid start", p_grid)):
        p, hist, rms = fit(clean, p0)
        paths.append((name, np.array([h[0] for h in hist])))
        ends[name] = dict(x_c=p[0], kappa=float(np.exp(p[1])), rms=rms / np.max(np.abs(clean)),
                          iterations=len(hist) - 1)
    amp = np.max(np.abs(clean))

    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    pc = ax.pcolormesh(x_cs, np.exp(logk), J / amp, cmap=SEQ_CMAP + "_r", shading="nearest",
                       norm=plt.matplotlib.colors.LogNorm(vmin=3e-3, vmax=1))
    ax.contour(x_cs, np.exp(logk), J / amp, levels=[0.03, 0.1, 0.3], colors=INK2,
               linewidths=0.6)
    for (name, path), c in zip(paths, (ORANGE, AQUA)):
        ax.plot(path[:, 0], np.exp(path[:, 1]), "o-", color=c, ms=3, lw=1.2,
                label=f"Gauss-Newton, {name}")
    ax.plot(TRUE["x_c"], TRUE["kappa"], "*", color=INK, ms=10, label="true crack")
    ax.set(yscale="log", xlabel="crack location $x_c$", ylabel=r"crack stiffness $\kappa$",
           title=r"RMS misfit / max$|w|$, noise-free data")
    ax.grid(False)
    ax.legend(loc="upper right", fontsize=7)
    fig.colorbar(pc, ax=ax, pad=0.02)
    fig.tight_layout()
    save(fig, "id_landscape")
    return ends


def figure_noise(t, clean, grids):
    print("noise study")
    levels = [0.0, 0.01, 0.02, 0.05]
    n_rep = 3
    amp = np.max(np.abs(clean))
    res = {"breathing": [], "linear": []}
    example = {}
    for eta in levels:
        for rep in range(1 if eta == 0 else n_rep):
            data = clean + eta * amp * RNG.standard_normal(clean.size)
            for model in res:
                br = model == "breathing"
                p0, _ = grid_start(data, grids[model])
                p, _, rms = fit(data, p0, breathing=br)
                res[model].append(dict(eta=eta, x_c=p[0], kappa=float(np.exp(p[1])),
                                       rms=rms / amp))
                if eta == 0.02 and rep == 0:
                    example[model] = model_tip(p, br)
                    example["data"] = data
            print(f"  eta={eta}: breathing {res['breathing'][-1]}, linear {res['linear'][-1]}")

    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.4), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    m = t <= 5.0
    ax[0].plot(t[m], example["data"][m] / amp, ".", color=INK2, ms=2.5, label="data (2% noise)")
    ax[0].plot(t[m], example["breathing"][m] / amp, color=BLUE, label="breathing fit")
    ax[0].plot(t[m], example["linear"][m] / amp, color=ORANGE, label="linear fit")
    ax[0].set(xlabel="$t$", ylabel=r"$w(1,t)\,/\,\max|w|$", title="(a) fitted tip response")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(0.3, -0.08), fontsize=7)
    for model, c, dx in (("breathing", BLUE, -0.0015), ("linear", ORANGE, 0.0015)):
        e = np.array([r["eta"] for r in res[model]]) + dx
        ax[1].plot(100 * e, [r["kappa"] for r in res[model]], "o", color=c, ms=4, label=model)
        ax[2].plot(100 * e, [r["x_c"] for r in res[model]], "o", color=c, ms=4)
    ax[1].axhline(TRUE["kappa"], color=INK, lw=0.8, ls="--")
    ax[2].axhline(TRUE["x_c"], color=INK, lw=0.8, ls="--")
    ax[1].set(xlabel="noise level (%)", ylabel=r"identified $\kappa$", title=r"(b) stiffness $\kappa$")
    ax[2].set(xlabel="noise level (%)", ylabel=r"identified $x_c$", title="(c) location $x_c$")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "id_noise")
    return res


def main():
    t, clean = make_data()
    out = {"true": TRUE}
    print("model grids")
    grids = {"breathing": model_grid(True), "linear": model_grid(False)}
    out["landscape"] = figure_landscape(t, clean, grids["breathing"])
    out["noise"] = figure_noise(t, clean, grids)
    with open(DATA_DIR / "identification.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
