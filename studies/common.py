"""Shared settings and helpers for the study scripts (not part of the method)."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from crackbeam import CrackParams, build_mesh, static_deflection, uniform_load, simulate

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "report" / "figures"
DATA_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Simulation parameters chosen from the convergence study (studies/verification.py).
N_ELEM = 20
DT = 1e-3

# Categorical colours in fixed order (validated reference palette), plus text inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
SEQ_CMAP = "Blues"

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
    "mathtext.fontset": "cm",
})


def save(fig, name):
    path = FIG_DIR / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


def release(params, n_elem=N_ELEM, dt=DT, t_end=20.0, load=1.0, n_left=None, **kw):
    """Release test: hold the beam under a uniform load, then remove the load at t = 0.

    load > 0 bends the beam so that the crack is open at t = 0.
    """
    mesh = build_mesh(n_elem, params.x_c, n_left)
    q0 = static_deflection(mesh, params, uniform_load(mesh, load))
    return simulate(mesh, params, q0, np.zeros_like(q0), dt, t_end, **kw)


def mean_frequency(t, y):
    """Mean angular frequency from upward zero crossings (linear interpolation)."""
    i = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    tc = t[i] - y[i] * (t[i + 1] - t[i]) / (y[i + 1] - y[i])
    if len(tc) < 2:
        return np.nan
    return 2 * np.pi * (len(tc) - 1) / (tc[-1] - tc[0])


def harmonic_amplitudes(t, y, omega, n_harm=3):
    """Amplitudes of y at omega, 2 omega, ... over a whole number of periods (Hann window)."""
    period = 2 * np.pi / omega
    n_per = int((t[-1] - t[0]) // period)
    mask = t <= t[0] + n_per * period
    tt, yy = t[mask], y[mask] - y[mask].mean()
    w = np.hanning(len(tt))
    amps = []
    for k in range(1, n_harm + 1):
        c = np.trapezoid(yy * w * np.exp(-1j * k * omega * tt), tt)
        amps.append(2 * np.abs(c) / np.trapezoid(w, tt))
    return np.array(amps)


def bilinear_frequency(omega_open, omega_closed):
    """Single-mode bilinear-oscillator estimate: half a period on each branch."""
    return 2 * omega_open * omega_closed / (omega_open + omega_closed)


def log_xticks(ax, values, fmt="{:g}"):
    """Major x ticks at the given values with plain labels; no minor labels."""
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    ax.xaxis.set_major_locator(FixedLocator(values))
    labels = [re.sub(r"e([+-])0*(\d)", r"e\1\2", fmt.format(v)) for v in values]
    ax.xaxis.set_major_formatter(FixedFormatter(labels))
    ax.xaxis.set_minor_formatter(NullFormatter())


def sci(x, digits=1):
    """Format a number as mathtext scientific notation, e.g. $7.0\\times10^{-4}$."""
    m, e = f"{x:.{digits}e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"
